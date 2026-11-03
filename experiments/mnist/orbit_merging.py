"""Finite-group-invariant coordinate partitions with permutation-compatible nonlinearities.

Unlike whole-field clustering, output orbits may be smaller than regular fields.
All maps remain literal coordinate averages/copies. The greedy objective is
Ward reconstruction loss on standardized activation correlations, not ZipIt's
alpha/beta recurrence. A regular-only control uses exactly the same objective.
"""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from experiments.mnist.finite_group import planar_group, quotient_types, quotient_rank_reachable
from experiments.mnist.task_study import PrefixTaskMerge
from experiments.mnist.zipit import ZipMap


def load_orbit_maps(path):
    """Read older local maps with NumPy scalar metadata using restricted loading."""
    core = np._core if hasattr(np, "_core") else np.core
    with torch.serialization.safe_globals(
        [core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    ):
        value = torch.load(path, map_location="cpu", weights_only=True)

    def plain(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, dict):
            return {key: plain(v) for key, v in item.items()}
        if isinstance(item, list):
            return [plain(v) for v in item]
        if isinstance(item, tuple):
            return tuple(plain(v) for v in item)
        return item

    return plain(value)


def summarize_comparison(baseline, orbit_dirs):
    """Join completed baselines and frozen reconstruction runs by source pair."""
    import json
    import statistics
    from collections import defaultdict
    from pathlib import Path
    from common.runtime import write_json

    from experiments.mnist.task_study import same_training_recipe

    manifest = json.loads((baseline / "summary_protocol.json").read_text())
    recipe = manifest["recipe"]
    protocol = dict(
        config=dict(training=recipe["training"], merging=recipe["merging"]),
        calibration_indices=recipe["calibration_indices"],
    )
    rows = json.loads((baseline / "results.json").read_text())
    source_records = {}
    for row in rows:
        source_records.setdefault(row["replicate"], row["source_records"])
    seen = set()
    expected_depths = protocol["config"]["merging"]["prefix_depths"]
    methods = ("orbit_ward_regular", "orbit_ward_mixed")
    for directory in orbit_dirs:
        current = json.loads((directory / "protocol.json").read_text())
        complete = json.loads((directory / "complete.json").read_text())
        values = json.loads((directory / "results.json").read_text())
        pair = current["replicate"]
        if pair in seen or pair not in source_records:
            raise ValueError("Duplicate or unknown reconstruction source pair")
        if (
            not same_training_recipe(current["config"]["training"], protocol["config"]["training"])
            or current["config"]["merging"] != protocol["config"]["merging"]
            or complete["test_evaluated"]
            or current["test_evaluated"]
        ):
            raise ValueError("Reconstruction comparison uses a different protocol")
        if [r["sha256"] for r in current["sources"]] != [
            r["sha256"] for r in source_records[pair]
        ] or current["calibration_indices"] != protocol["calibration_indices"]:
            raise ValueError("Reconstruction sources or calibration differ from baseline")
        coverage = {(r["method"], r["prefix_depth"]) for r in values}
        expected = {(m, d) for m in methods for d in expected_depths}
        if coverage != expected or len(values) != len(expected) or complete["rows"] != len(values):
            raise ValueError("Incomplete reconstruction depth comparison")
        for row in values:
            if row["kind"] != "shared" or not row["strict_reload_passed"]:
                raise ValueError("Expected verified actual shared-prefix models")
            rows.append(
                dict(
                    row,
                    replicate=pair,
                    beta=None,
                    batch_norm_policy="training_reset",
                    source_records=source_records[pair],
                )
            )
        seen.add(pair)
    if seen != set(source_records):
        raise ValueError("Missing reconstruction source pairs")
    groups = defaultdict(list)
    for row in rows:
        key = (row["method"], row["prefix_depth"], row.get("beta"), row["batch_norm_policy"])
        groups[key].append(row)
    aggregate = []
    metrics = ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy")
    for (method, depth, beta, policy), values in sorted(
        groups.items(), key=lambda item: str(item[0])
    ):
        if len(values) != len(seen) or len({r["replicate"] for r in values}) != len(seen):
            raise ValueError("Candidate coverage differs across source pairs")
        entry = dict(
            method=method,
            prefix_depth=depth,
            beta=beta,
            batch_norm_policy=policy,
            pairs=len(values),
            max_invariance_mse=max(r["mean_invariance_error"] for r in values),
        )
        for metric in metrics:
            entry[metric] = dict(
                mean=statistics.mean(r[metric] for r in values),
                sd=statistics.stdev(r[metric] for r in values) if len(values) > 1 else 0.0,
            )
        aggregate.append(entry)
    differences = []
    for depth in expected_depths:
        scalar = {
            r["replicate"]: r
            for r in rows
            if r["method"] == "official_scalar"
            and r["prefix_depth"] == depth
            and r.get("beta") == 1.0
        }
        if set(scalar) != seen:
            raise ValueError("Missing frozen beta=1 scalar reference")
        for method in methods:
            values = [
                100 * (r["mean_task_accuracy"] - scalar[r["replicate"]]["mean_task_accuracy"])
                for r in rows
                if r["method"] == method and r["prefix_depth"] == depth
            ]
            differences.append(
                dict(
                    method=method,
                    prefix_depth=depth,
                    pairs=len(values),
                    task_mean_delta_pp=statistics.mean(values),
                    sample_sd_pp=statistics.stdev(values) if len(values) > 1 else 0.0,
                    wins=sum(v > 0 for v in values),
                )
            )
    recovery = []
    for record in manifest.get("inputs", []):
        directory = Path(record["directory"])
        for pair in sorted(seen):
            path = directory / f"pair_{pair}" / "checks.json"
            if path.exists():
                checks = json.loads(path.read_text())["official_automatic_duplicate_matching"]
                recovery.append(
                    dict(
                        replicate=pair,
                        fixtures=len(checks),
                        failed=[r for r in checks if not r["recovery_passed"]],
                    )
                )
    write_json(baseline / "comparison_rows.json", rows)
    write_json(
        baseline / "comparison.json",
        dict(summary=aggregate, paired_differences=differences, official_duplicate_audits=recovery),
    )
    lines = [
        "# Frozen scalar and equivariant reconstruction comparison",
        "",
        f"Dataset: {protocol['config']['training'].get('dataset', 'mnist')}; {len(seen)} independent source pairs. Validation only; no gradient-based merge fitting.",
        "",
        "| Shared convs | Method | Task A | Task B | Task mean +/- SD | Joint +/- SD | Maximum invariance MSE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    primary = ("official_scalar", "phase_blind_fields", "group_aware", *methods)
    for depth in expected_depths:
        for method in primary:
            r = next(
                r
                for r in aggregate
                if r["method"] == method
                and r["prefix_depth"] == depth
                and r["beta"] == (None if method in methods else 1.0)
            )
            mean, joint = r["mean_task_accuracy"], r["joint_accuracy"]
            lines.append(
                f"| {depth}/6 | {method} | {100*r['task_a_accuracy']['mean']:.2f}% | {100*r['task_b_accuracy']['mean']:.2f}% | {100*mean['mean']:.2f} +/- {100*mean['sd']:.2f}% | {100*joint['mean']:.2f} +/- {100*joint['sd']:.2f}% | {r['max_invariance_mse']:.2e} |"
            )
    lines += [
        "",
        "Scalar/old field primary conditions use beta=1; beta=0.125, custom-scalar, unmerged sources and weight averaging are retained in comparison.json. Reconstruction rules have no alpha/beta penalty. Shared widths, source checkpoints and training-only calibration/BN policy are matched. Expanded filters do not establish native storage or latency savings.",
        "",
    ]
    if recovery:
        fixtures = sum(r["fixtures"] for r in recovery)
        failed = sum(len(r["failed"]) for r in recovery)
        lines += [
            f"Official automatic duplicate recovery: {fixtures-failed}/{fixtures} passed. "
            + (
                "Pairs with failures remain diagnostic baseline comparisons; inspect their checks.json."
                if failed
                else "Explicit transport and automatic matching are separate checks."
            ),
            "",
        ]
    else:
        lines += ["Automatic duplicate-recovery audit records were unavailable to this join.", ""]
    (baseline / "comparison.md").write_text("\n".join(lines))
    write_json(
        baseline / "comparison_complete.json",
        dict(pairs=len(seen), rows=len(rows), test_evaluated=False),
    )
    print(f"Saved frozen comparison to {baseline / 'comparison.md'}", flush=True)


def action_orbits(action):
    if action.ndim == 3:
        permutations = action.argmax(1)
        remaining, orbits = set(range(action.shape[1])), []
        while remaining:
            start = min(remaining)
            orbit = sorted(set(permutations[:, start].tolist()))
            if start not in orbit or not set(orbit) <= remaining:
                raise ValueError("Matrices do not describe a complete group action")
            remaining.difference_update(orbit)
            orbits.append(orbit)
        return orbits
    permutation = action.argmax(0).tolist()
    remaining = set(range(len(permutation)))
    orbits = []
    while remaining:
        start = min(remaining)
        orbit, current = [], start
        while current not in orbit:
            orbit.append(current)
            current = permutation[current]
        if current != start:
            raise ValueError("Expected a permutation action")
        remaining.difference_update(orbit)
        orbits.append(orbit)
    return orbits


def quotient_action(unmerge, element=1, group_name="C4"):
    width = unmerge.shape[0]
    group = planar_group(group_name)
    rho = torch.kron(
        torch.eye(width // group.order, dtype=unmerge.dtype, device=unmerge.device),
        group.left_regular_matrix(element).to(unmerge),
    )
    m = (unmerge / unmerge.sum(0, keepdim=True)).T
    action = m @ rho @ unmerge
    if not torch.allclose(rho @ unmerge, unmerge @ action, atol=1e-6, rtol=0):
        raise ValueError("Partition has no consistent induced group action")
    if not torch.allclose(
        action @ action.T,
        torch.eye(len(action), dtype=action.dtype, device=action.device),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Induced action is not a permutation")
    return action


def quotient_actions(unmerge, group_name):
    """Every group matrix, not just a rotation generator."""
    return torch.stack(
        [quotient_action(unmerge, g, group_name) for g in range(planar_group(group_name).order)]
    )


@lru_cache(None)
def reachable(n1, n2, n4, target):
    """Ranks of C4-set quotients; prevents a greedy step stranding the budget."""
    for k4 in range(min(n4, target // 4) + 1):
        for k2 in range(min(n4 + n2 - k4, (target - 4 * k4) // 2) + 1):
            k1 = target - 4 * k4 - 2 * k2
            if k4 + k2 + k1 > n1 + n2 + n4:
                continue
            if n1 and not k1:
                continue
            if n2 and not (k1 or k2):
                continue
            if n4 and not (k1 or k2 or k4):
                continue
            return True
    return False


def orbit_ward(correlation, target, regular_only=False, group_name="C4"):
    """Coarsen coordinate clusters by all group translates of an identification."""
    group = planar_group(group_name)
    catalog = quotient_types(group_name) if group_name == "D4" else None
    c = correlation.detach().double().cpu().numpy()
    n = len(c)
    if c.shape != (n, n) or n % group.order or not 0 < target <= n:
        raise ValueError("Expected complete source fields and a valid target")
    offsets = group.order * np.arange(n // group.order)[:, None]
    source_translations = [
        (offsets + group.multiplication[g].numpy()).reshape(-1) for g in range(group.order)
    ]
    # For a valid initial partition, ordinary coordinates each form a singleton.
    clusters = [np.array([i]) for i in range(n)]
    history = []
    while len(clusters) > target:
        k = len(clusters)
        labels = np.empty(n, dtype=int)
        for index, members in enumerate(clusters):
            labels[members] = index
        representatives = np.array([members[0] for members in clusters])
        translations = [labels[t[representatives]] for t in source_translations]
        sizes = np.array([len(members) for members in clusters])
        products = np.array([[c[np.ix_(a, b)].sum() for b in clusters] for a in clusters])
        current_orbits = []
        seen = set()
        for i in range(k):
            if i not in seen:
                orbit = set(int(t[i]) for t in translations)
                seen.update(orbit)
                current_orbits.append(orbit)
        if catalog is None:
            base_counts = {d: sum(len(o) == d for o in current_orbits) for d in (1, 2, 4)}
        else:

            def orbit_type(start, owners=None):
                stabilized = tuple(
                    g
                    for g, t in enumerate(translations)
                    if (int(t[start]) if owners is None else owners[int(t[start])]) == start
                )
                return catalog["lookup"][stabilized]

            current_types = {min(o): orbit_type(min(o)) for o in current_orbits}
            base_counts = {
                d: sum(t == d for t in current_types.values()) for d in range(len(catalog["sizes"]))
            }
        best, seen_proposals = None, set()
        for left in range(k):
            for right in range(left + 1, k):
                parent = {}

                def find(i):
                    parent.setdefault(i, i)
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                for t in translations:
                    a, b = find(int(t[left])), find(int(t[right]))
                    if a != b:
                        parent[max(a, b)] = min(a, b)
                components = {}
                for i in list(parent):
                    components.setdefault(find(i), []).append(i)
                components = tuple(
                    sorted(tuple(sorted(v)) for v in components.values() if len(v) > 1)
                )
                if components in seen_proposals:
                    continue
                seen_proposals.add(components)
                reduction = sum(len(component) - 1 for component in components)
                if k - reduction < target:
                    continue
                changed = {i for component in components for i in component}
                affected = [orbit for orbit in current_orbits if orbit & changed]
                # Compute orbit sizes of the changed quotient without scanning
                # unaffected coordinates for every proposal.
                owners = {i: min(component) for component in components for i in component}
                new_nodes = {owners[i] for i in changed}
                new_orbits = []
                new_types = []
                while new_nodes:
                    start = min(new_nodes)
                    orbit = {owners[int(t[start])] for t in translations}
                    new_nodes.difference_update(orbit)
                    new_orbits.append(orbit)
                    if catalog is not None:
                        new_types.append(orbit_type(start, owners))
                if catalog is None:
                    counts = {
                        d: base_counts[d]
                        - sum(len(o) == d for o in affected)
                        + sum(len(o) == d for o in new_orbits)
                        for d in (1, 2, 4)
                    }
                    if regular_only and (counts[1] or counts[2]):
                        continue
                    if not reachable(counts[1], counts[2], counts[4], target):
                        continue
                else:
                    counts = tuple(
                        base_counts[d]
                        - sum(current_types[min(o)] == d for o in affected)
                        + new_types.count(d)
                        for d in range(len(catalog["sizes"]))
                    )
                    if regular_only:
                        if target % group.order or any(
                            count and size != group.order
                            for count, size in zip(counts, catalog["sizes"])
                        ):
                            continue
                    elif not quotient_rank_reachable(counts, target, group_name):
                        continue
                loss = 0.0
                for component in components:
                    ids = list(component)
                    loss += sum(products[i, i] / sizes[i] for i in ids)
                    loss -= products[np.ix_(ids, ids)].sum() / sizes[ids].sum()
                ranked = (loss / reduction, loss, components)
                if best is None or ranked[:2] < best[:2]:
                    best = ranked
        if best is None:
            raise RuntimeError("No orbit-consistent coarsening reaches the requested width")
        _, loss, components = best
        removed = {i for component in components for i in component}
        replacements = {
            min(component): np.concatenate([clusters[i] for i in component])
            for component in components
        }
        clusters = [
            replacements[i] if i in replacements else clusters[i]
            for i in range(k)
            if i not in removed or i in replacements
        ]
        history.append(
            dict(delta_standardized_sse=float(loss), coordinate_reduction=k - len(clusters))
        )
    u = torch.zeros(n, target)
    for i, members in enumerate(clusters):
        u[members, i] = 1
    m = (u / u.sum(0, keepdim=True)).T
    action = quotient_action(u) if group_name == "C4" else quotient_actions(u, group_name)
    orbits = action_orbits(action)
    return ZipMap(
        m,
        u,
        dict(
            matcher="orbit-closed Ward",
            regular_only=regular_only,
            objective="increase in standardized reconstruction SSE per removed coordinate",
            orbit_sizes=[len(o) for o in orbits],
            cluster_sizes=[len(c) for c in clusters],
            history=history,
        ),
    )


class OrbitBatchNorm(nn.Module):
    """Normalize jointly over coordinates in each permutation orbit and space."""

    def __init__(self, orbits, source):
        super().__init__()
        self.banks = nn.ModuleDict()
        self.width = sum(map(len, orbits))
        for size in sorted({len(orbit) for orbit in orbits}):
            selected = [orbit for orbit in orbits if len(orbit) == size]
            indices = torch.tensor(
                [i for orbit in selected for i in orbit], device=source.weight.device
            )
            self.register_buffer(f"indices_{size}", indices)
            bank = nn.BatchNorm3d(
                len(selected),
                eps=source.eps,
                momentum=source.momentum,
                device=source.weight.device,
                dtype=source.weight.dtype,
            )
            with torch.no_grad():
                for name in ("weight", "bias", "running_mean", "running_var"):
                    values = (
                        getattr(source, name)
                        .index_select(0, indices)
                        .reshape(len(selected), size)
                        .mean(1)
                    )
                    getattr(bank, name).copy_(values)
                bank.num_batches_tracked.copy_(source.num_batches_tracked)
            self.banks[str(size)] = bank

    def forward(self, value):
        result = torch.zeros_like(value)
        for size, bank in self.banks.items():
            size = int(size)
            indices = getattr(self, f"indices_{size}")
            selected = value.index_select(1, indices)
            normalized = bank(
                selected.reshape(len(value), len(indices) // size, size, *value.shape[2:])
            )
            result = result.index_copy(1, indices, normalized.reshape_as(selected))
        return result


def mixed_orbit_prefix(sources, maps, depth):
    # Construction first uses scalar-shaped BN vectors; replace them with
    # strictly orbit-tied normalization, including the retained source suffixes.
    order = sources[0].group_order
    group_name = {4: "C4", 8: "D4"}[order]
    model = PrefixTaskMerge(sources, maps, depth)
    for index in range(depth):
        action = (
            quotient_action(maps[index].unmerge)
            if order == 4
            else quotient_actions(maps[index].unmerge, group_name)
        )
        model.register_buffer(f"action_{index}", action)
        model.prefix.batch_norms[index] = OrbitBatchNorm(
            action_orbits(action), model.prefix.batch_norms[index]
        )
    for suffix in model.suffixes:
        for index in range(depth, 6):
            orbits = [
                list(range(order * f, order * f + order)) for f in range(suffix.fields[index])
            ]
            suffix.batch_norms[index] = OrbitBatchNorm(orbits, suffix.batch_norms[index])
    return model


class ProjectedSources(nn.Module):
    """Compression-only diagnostic: retain both original computations explicitly."""

    def __init__(self, sources, maps, nodes):
        super().__init__()
        import copy

        self.sources = nn.ModuleList(copy.deepcopy(source) for source in sources)
        self.nodes = tuple(nodes)
        for index in self.nodes:
            self.register_buffer(f"projection_{index}", maps[index].unmerge @ maps[index].merge)

    def forward(self, images):
        from experiments.mnist.task_study import apply_block

        values = [images * source.mask for source in self.sources]
        for index in range(6):
            values = [
                apply_block(source, index, value) for source, value in zip(self.sources, values)
            ]
            if index in self.nodes:
                joint = torch.cat(values, 1)
                joint = torch.einsum("ij,bjhw->bihw", getattr(self, f"projection_{index}"), joint)
                values = list(joint.chunk(2, 1))
        outputs = []
        for source, value in zip(self.sources, values):
            value = source._pool(value, source.pool3_filter, 1, 0)
            value = (
                value.reshape(len(value), source.fields[-1], source.group_order, *value.shape[2:])
                .max(2)
                .values
            )
            outputs.append(source.fully_net(value.flatten(1)))
        return torch.cat(outputs, 1)


def diagnose(
    config,
    source,
    baseline,
    output,
    root,
    device,
    replicate,
    replication=False,
    depths=None,
    reference=None,
):
    """Audit one pair and compare regular-only/mixed-orbit restrictions separately."""
    import json
    import time
    from pathlib import Path
    from torch.utils.data import Subset
    from common.runtime import save_checkpoint, seed_everything, write_json
    from experiments.mnist import task_study as study
    from experiments.mnist.study import canonical_state
    from experiments.mnist.zipit_eq import expand_equivariant_model

    if output.exists():
        raise FileExistsError(f"Choose a fresh diagnostic directory: {output}")
    output.mkdir(parents=True)
    training, settings = config["training"], config["merging"]
    group = planar_group(training.get("group", "C4"))
    depths = [2] if depths is None else list(depths)
    if not depths or len(set(depths)) != len(depths) or any(d not in range(1, 7) for d in depths):
        raise ValueError("Select distinct prefix depths in 1..6")
    if not replication and depths != [2]:
        raise ValueError("Custom prefix depths require replication mode")
    max_depth = max(depths) if replication else 2
    torch.set_num_threads(training["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(replicate)
    old = json.loads((baseline / "protocol.json").read_text())
    if (
        not study.same_training_recipe(old["config"]["training"], training)
        or old["config"]["merging"] != settings
    ):
        raise ValueError("Baseline and diagnostic settings differ")
    _, validation, split = study.training_data(root, training)
    if json.loads((source / "split_indices.json").read_text()) != split:
        raise ValueError("Source split differs")
    native = []
    sources = []
    for task in ("a", "b"):
        model, payload, digest = study._load_endpoint(
            source, training, "eq", task, replicate, device
        )
        if not study.same_training_recipe(payload["config"], training):
            raise ValueError("Source training recipe differs")
        native.append(model)
        sources.append(dict(task=task, seed=payload["model_seed"], sha256=digest))
    old_sources = json.loads((baseline / f"pair_{replicate}/sources.json").read_text())
    if [r["sha256"] for r in old_sources] != [r["sha256"] for r in sources]:
        raise ValueError("Source checkpoints changed")
    native_states = [canonical_state(model) for model in native]
    tied = [expand_equivariant_model(model, True).to(device).eval() for model in native]
    scalar = [expand_equivariant_model(model, False).to(device).eval() for model in native]
    indices = old["calibration_indices"]
    if set(indices) & set(split["validation"]):
        raise ValueError("Calibration leaks into validation")
    dataset = validation.dataset
    cal = study.make_loader(Subset(dataset, indices), training, device, training["split_seed"])
    val = study.make_loader(validation, training, device, training["split_seed"])
    images = next(iter(cal))[0][: settings["probe_examples"]].to(device)
    stats = torch.load(
        baseline / f"pair_{replicate}/activation_statistics.pt",
        map_location="cpu",
        weights_only=True,
    )
    cached = None
    if reference is not None:
        ref_protocol = json.loads((reference / "protocol.json").read_text())
        if (
            ref_protocol["sources"] != sources
            or ref_protocol["calibration_indices"] != indices
            or ref_protocol["config"] != config
        ):
            raise ValueError("Reference maps use different sources, settings or calibration data")
        cached = load_orbit_maps(reference / "maps.pt")
    variants = {}
    audit = []
    for method in ("official_scalar", "phase_blind_fields", "group_aware"):
        stored = torch.load(
            baseline / f"pair_{replicate}/{method}_beta1.0_maps.pt",
            map_location="cpu",
            weights_only=True,
        )
        maps = [ZipMap(row["merge"], row["unmerge"], row["metadata"]) for row in stored]
        variants[method] = maps
    for regular_only in (True, False):
        method = "orbit_ward_regular" if regular_only else "orbit_ward_mixed"
        maps = []
        for index, record in enumerate(stats[:max_depth]):
            if cached is not None and index < len(cached[method]):
                item = cached[method][index]
                mapping = ZipMap(
                    item["merge"].clone(),
                    item["unmerge"].clone(),
                    dict(item["metadata"], reused_reference=True),
                )
                maps.append(mapping)
                print(f"{method} layer {index+1}: reused frozen map", flush=True)
                continue
            correlation, _, _ = study.similarities(record, group.name)
            started = time.perf_counter()
            mapping = orbit_ward(correlation, len(correlation) // 2, regular_only, group.name)
            mapping.metadata["seconds"] = time.perf_counter() - started
            maps.append(mapping)
            print(f'{method} layer {index+1}: orbits={mapping.metadata["orbit_sizes"]}', flush=True)
        variants[method] = maps
    for method, maps in variants.items():
        for index, mapping in enumerate(maps[:max_depth]):
            m, u = mapping.merge.double(), mapping.unmerge.double()
            moment = stats[index]["product"] / stats[index]["count"]
            error = u @ m - torch.eye(len(u), dtype=torch.float64)
            rms = float(((error @ moment @ error.T).trace() / moment.trace()).clamp_min(0).sqrt())
            clusters = [torch.where(u[:, k] != 0)[0].tolist() for k in range(u.shape[1])]
            same = [c for c in clusters if len({i // group.order for i in c}) == 1]
            try:
                action = (
                    quotient_action(u) if group.name == "C4" else quotient_actions(u, group.name)
                )
                orbits = [len(orbit) for orbit in action_orbits(action)]
                action_residual = 0.0
            except ValueError:
                residuals = []
                for g in range(group.order):
                    rho = torch.kron(
                        torch.eye(len(u) // group.order, dtype=u.dtype),
                        group.left_regular_matrix(g).to(u),
                    )
                    proposed = torch.linalg.pinv(u) @ rho @ u
                    residuals.append(float((rho @ u - u @ proposed).abs().max()))
                action_residual = max(residuals)
                orbits = None
            audit.append(
                dict(
                    method=method,
                    layer=index + 1,
                    activation_reconstruction_rms=rms,
                    single_field_clusters=len(same),
                    actual_within_field_merges=sum(len(c) - 1 for c in same),
                    single_field_cluster_sizes=[len(c) for c in same],
                    orbit_sizes=orbits,
                    induced_action_residual=action_residual,
                    metadata=mapping.metadata,
                )
            )
    write_json(output / "map_audit.json", audit)
    protocol = dict(
        config=config,
        replicate=replicate,
        sources=sources,
        baseline=str(baseline.resolve()),
        calibration_indices=indices,
        selection=(
            "replication of rules developed on pair 1"
            if replication
            else "weakest observed pair, exploratory"
        ),
        replication=replication,
        prefix_depths=depths,
        reference_maps=str(reference.resolve()) if reference is not None else None,
        objective="same Ward objective for regular-only and mixed-orbit controls",
        test_evaluated=False,
        code_sha256=study.checkpoint_sha256(Path(__file__).resolve()),
    )
    write_json(output / "protocol.json", protocol)
    torch.save(
        {
            key: [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
            for key, maps in variants.items()
        },
        output / "maps.pt",
    )

    def build(method, kind, nodes, maps):
        base = scalar if method == "official_scalar" or method.startswith("orbit_ward") else tied
        if kind == "projection":
            return ProjectedSources(base, maps, nodes).to(device)
        depth = max(nodes) + 1
        if method.startswith("orbit_ward"):
            return mixed_orbit_prefix(scalar, maps, depth).to(device)
        # Current group maps have regular fields; rebuild with exact orbit-tied
        # BN using their induced action, which is functionally the same tying.
        return (
            mixed_orbit_prefix(scalar, maps, depth).to(device)
            if method != "official_scalar"
            else study.PrefixTaskMerge(base, maps, depth).to(device)
        )

    results = []
    for method, maps in variants.items():
        if replication and not method.startswith("orbit_ward"):
            continue
        profiles = (
            tuple(("shared", tuple(range(depth))) for depth in depths)
            if replication
            else (
                ("projection", (0,)),
                ("projection", (1,)),
                ("projection", (0, 1)),
                ("shared", (0,)),
                ("shared", (0, 1)),
            )
        )
        for kind, nodes in profiles:
            label = f"{method}_{kind}_" + "".join(str(i + 1) for i in nodes)
            model = build(method, kind, nodes, maps)
            # All rows share the same training-only reset policy.
            study.recalibrate_batch_norm(model, cal, device, settings["recalibration_examples"])
            model.eval()
            checkpoint = output / f"{label}.pt"
            save_checkpoint(
                checkpoint, model, dict(method=method, kind=kind, nodes=nodes, config=config)
            )
            restored = build(method, kind, nodes, maps)
            restored.train()
            restored.load_state_dict(
                torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"],
                strict=True,
            )
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
            metrics, predictions = study.evaluate(restored, val, device, group_name=group.name)
            if (
                kind == "shared"
                and nodes == (0, 1)
                and method in ("official_scalar", "phase_blind_fields", "group_aware")
            ):
                reference_metrics = json.loads(
                    (
                        baseline / f"pair_{replicate}/{method}_beta1.0_depth2/metrics.json"
                    ).read_text()
                )
                if (
                    abs(metrics["mean_task_accuracy"] - reference_metrics["mean_task_accuracy"])
                    > 2e-4
                ):
                    raise AssertionError(f"Failed to recover saved baseline: {label}")
            hidden = None
            if kind == "shared":
                with torch.inference_mode():
                    reference = restored.shared_features(images)
                    width = reference.shape[1]
                    errors = []
                    for g, (_, transform) in enumerate(study.symmetry_actions(group.name)):
                        if method == "official_scalar":
                            action = torch.kron(
                                torch.eye(width // group.order, device=device),
                                group.left_regular_matrix(g).to(device),
                            )
                        else:
                            action = quotient_action(maps[max(nodes)].unmerge, g, group.name).to(
                                device
                            )
                        expected = torch.einsum("ij,bjhw->bihw", action, transform(reference))
                        actual = restored.shared_features(transform(images))
                        errors.append(
                            float(
                                (actual - expected).square().mean().sqrt()
                                / expected.square().mean().sqrt().clamp_min(1e-12)
                            )
                        )
                    hidden = max(errors)
            if (
                method != "official_scalar"
                and max(row["max_logit_rotation_error"] for row in metrics["tasks"].values()) > 1e-3
            ):
                raise AssertionError(f"Equivariance failed: {label}")
            row = dict(
                label=label,
                method=method,
                kind=kind,
                nodes=nodes,
                prefix_depth=max(nodes) + 1,
                **metrics,
                hidden_relative_rms=hidden,
                **study.resources(restored),
                retained_source_prefixes=(kind == "projection"),
                strict_reload_passed=True,
            )
            results.append(row)
            write_json(output / "results.json", results)
            torch.save(predictions, output / f"{label}_predictions.pt")
            print(
                f'{label}: A={100*row["task_a_accuracy"]:.2f} B={100*row["task_b_accuracy"]:.2f} mean={100*row["mean_task_accuracy"]:.2f} inv={row["mean_invariance_error"]:.2e}',
                flush=True,
            )
    lines = [
        f"# {group.name} compression and orbit comparison",
        "",
        f"Pair {replicate} (seeds {replicate}/{10000+replicate}), development validation only. "
        + (
            "Replication of the matching rules developed on pair 1. "
            if replication
            else "The pair was selected after examining results; all findings are exploratory. "
        )
        + "Projection rows retain both source computations. Shared rows physically share the listed prefix. Ward regular/mixed controls use identical standardized reconstruction objectives and no alpha/beta penalty.",
        "",
        "| Method | Construction | Interfaces | Task A | Task B | Mean | Invariance MSE |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f'| {row["method"]} | {row["kind"]} | {row["nodes"]} | {100*row["task_a_accuracy"]:.2f}% | {100*row["task_b_accuracy"]:.2f}% | {100*row["mean_task_accuracy"]:.2f}% | {row["mean_invariance_error"]:.2e} |'
        )
    lines += [
        "",
        "Interfaces are zero-based convolution indices. Mixed quotient actions, coordinate cluster sizes and reconstruction errors are recorded in map_audit.json. All orbit norms tie parameters and normalization sets over actual action orbits. At depth six the decoder is applied before the original group pooling and task readouts. No map is pushed through ReLU as an exact identity. These are lossy models.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(output / "complete.json", dict(rows=len(results), test_evaluated=False))
