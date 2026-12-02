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

from experiments.planar.finite_group import planar_group, quotient_types, quotient_rank_reachable
from experiments.planar.task_study import PrefixTaskMerge
from merging.planar.zipit import ZipMap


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


def summarize_comparison(baseline, orbit_dirs, scalar_dirs=(), confirmatory_replicates=()):
    """Join completed baselines and frozen reconstruction runs by source pair."""
    import json
    import statistics
    from collections import defaultdict
    from pathlib import Path
    from common.runtime import write_json

    from experiments.planar.task_study import same_training_recipe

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
    seen, coverage_by_pair = set(), {}
    scalar_recovery = []
    expected_depths = protocol["config"]["merging"]["prefix_depths"]
    allowed = {"ward_scalar", "orbit_ward_regular", "orbit_ward_mixed"}
    for directory in (*orbit_dirs, *scalar_dirs):
        current = json.loads((directory / "protocol.json").read_text())
        complete = json.loads((directory / "complete.json").read_text())
        values = json.loads((directory / "results.json").read_text())
        pair = current["replicate"]
        audit_path = directory / "scalar_duplicate_checks.json"
        if audit_path.exists():
            scalar_recovery.append(dict(replicate=pair, **json.loads(audit_path.read_text())))
        if pair not in source_records:
            raise ValueError("Unknown reconstruction source pair")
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
        if (
            len(coverage) != len(values)
            or complete["rows"] != len(values)
            or any(m not in allowed or d not in expected_depths for m, d in coverage)
        ):
            raise ValueError("Incomplete reconstruction depth comparison")
        previous = coverage_by_pair.setdefault(pair, set())
        if previous & coverage:
            raise ValueError("Duplicate reconstruction condition for a source pair")
        previous.update(coverage)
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
    methods = ("orbit_ward_regular", "orbit_ward_mixed")
    if any("ward_scalar" == m for c in coverage_by_pair.values() for m, _ in c):
        methods += ("ward_scalar",)
    expected = {(m, d) for m in methods for d in expected_depths}
    if any(c != expected for c in coverage_by_pair.values()):
        raise ValueError("Incomplete reconstruction depth comparison")
    confirmatory = set(confirmatory_replicates)
    if not confirmatory <= seen:
        raise ValueError("Confirmatory IDs must be included source pairs")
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
        fresh = [r for r in values if r["replicate"] in confirmatory]
        entry["confirmatory"] = (
            dict(
                pairs=len(fresh),
                **{
                    metric: dict(
                        mean=statistics.mean(r[metric] for r in fresh),
                        sd=statistics.stdev(r[metric] for r in fresh) if len(fresh) > 1 else 0.0,
                    )
                    for metric in metrics
                },
            )
            if fresh
            else None
        )
        aggregate.append(entry)
    from scipy.stats import t as student_t

    def paired_moments(deltas):
        values = [d["delta_pp"] for d in deltas]
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        radius = (
            student_t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))
            if len(values) > 1
            else None
        )
        return dict(
            pairs=len(values),
            task_mean_delta_pp=mean,
            sample_sd_pp=sd,
            wins=sum(v > 0 for v in values),
            ci95_pp=[mean - radius, mean + radius] if radius is not None else None,
            pair_differences=deltas,
        )

    comparisons = [(m, "official_scalar") for m in methods]
    if "ward_scalar" in methods:
        comparisons += [(m, "ward_scalar") for m in methods if m != "ward_scalar"]
    differences = []
    for depth in expected_depths:
        for method, reference_name in comparisons:
            reference = {
                r["replicate"]: r
                for r in rows
                if r["method"] == reference_name
                and r["prefix_depth"] == depth
                and r.get("beta") == (1.0 if reference_name == "official_scalar" else None)
            }
            if set(reference) != seen:
                raise ValueError("Missing frozen scalar reference")
            deltas = [
                dict(
                    replicate=r["replicate"],
                    delta_pp=100
                    * (r["mean_task_accuracy"] - reference[r["replicate"]]["mean_task_accuracy"]),
                )
                for r in rows
                if r["method"] == method and r["prefix_depth"] == depth
            ]
            fresh = [d for d in deltas if d["replicate"] in confirmatory]
            differences.append(
                dict(
                    method=method,
                    baseline=reference_name,
                    prefix_depth=depth,
                    **paired_moments(deltas),
                    confirmatory=paired_moments(fresh) if fresh else None,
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
        dict(
            summary=aggregate,
            paired_differences=differences,
            official_duplicate_audits=recovery,
            scalar_ward_duplicate_audits=scalar_recovery,
            confirmatory_replicates=sorted(confirmatory),
            uncertainty="paired Student-t 95% intervals across independent source pairs on one fixed data split; normal-difference approximation",
        ),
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
    if confirmatory:
        lines += [
            "Primary condition: two shared convolutions, mixed reconstruction versus official scalar and versus scalar Ward. New pairs were fixed in advance; no optional stopping. Initial pairs and the independent confirmatory cohort are also reported separately.",
            "",
        ]
        lines += [
            "Independent new-cohort validation results:",
            "",
            "| Depth | Method | New pairs | Task mean +/- SD | Joint +/- SD |",
            "|---|---|---:|---:|---:|",
        ]
        for depth in expected_depths:
            for method in primary:
                r = next(
                    r
                    for r in aggregate
                    if r["method"] == method
                    and r["prefix_depth"] == depth
                    and r["beta"] == (None if method in methods else 1.0)
                )["confirmatory"]
                mean, joint = r["mean_task_accuracy"], r["joint_accuracy"]
                lines.append(
                    f"| {depth}/6 | {method} | {r['pairs']} | {100*mean['mean']:.2f} +/- {100*mean['sd']:.2f}% | {100*joint['mean']:.2f} +/- {100*joint['sd']:.2f}% |"
                )
        lines.append("")
    lines += [
        "Paired differences in percentage points; Student-t 95% intervals assume approximately normal seed-pair differences on the fixed split.",
        "",
        "| Depth | Method | Baseline | All-pair mean [95% CI] | Wins | New-cohort mean [95% CI] |",
        "|---|---|---|---:|---:|---:|",
    ]

    def interval_text(r):
        ci = r["ci95_pp"]
        return (
            f"{r['task_mean_delta_pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
            if ci is not None
            else f"{r['task_mean_delta_pp']:+.2f}"
        )

    for r in differences:
        fresh = interval_text(r["confirmatory"]) if r["confirmatory"] else "n/a"
        lines.append(
            f"| {r['prefix_depth']}/6 | {r['method']} | {r['baseline']} | {interval_text(r)} | {r['wins']}/{r['pairs']} | {fresh} |"
        )
    lines.append("")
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
    if "ward_scalar" in methods:
        total = sum(len(a["fixtures"]) for a in scalar_recovery)
        passed = sum(r["recovery_passed"] for a in scalar_recovery for r in a["fixtures"])
        lines += [
            f"Scalar Ward duplicate recovery: {passed}/{total} passed; audit coverage {len(scalar_recovery)}/{len(seen)} source pairs. Incomplete or failed audits do not count as passed controls.",
            "",
        ]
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
    # A valid partition induces exact 0/1 permutations. Float32 averaging of
    # clusters of size seven can instead produce 1.000000119; validate in
    # double precision and store the exact combinatorial action.
    return torch.stack(
        [
            quotient_action(unmerge.double(), g, group_name).round().to(unmerge)
            for g in range(planar_group(group_name).order)
        ]
    )


def audit_partition_map(merge, unmerge, group_name):
    """Audit a saved partition without assuming its output is regular or closed.

    Free output orbits are reordered by g -> g*representative before checking
    the regular-kernel formula M[(a,g),(b,h)] = K[a,b,g^-1 h].
    """
    group = planar_group(group_name)
    m, u = merge.detach().double().cpu(), unmerge.detach().double().cpu()
    n, k = u.shape
    if m.shape != (k, n) or n % group.order or not torch.isfinite(m).all():
        raise ValueError("Expected finite maps with complete regular source fields")
    owners = u.argmax(1)
    indicators = torch.nn.functional.one_hot(owners, k).double()
    sizes = indicators.sum(0)
    if not torch.equal(u, indicators) or (sizes == 0).any():
        raise ValueError("Unmerge must copy to a nonempty disjoint partition")
    if (m * (1 - u.T)).abs().max() > 1e-12 or (m.square().sum(1) == 0).any():
        raise ValueError("Merge rows must have disjoint support matching the partition")
    mean = (u / sizes).T
    representatives = torch.tensor([torch.where(owners == i)[0][0] for i in range(k)])
    offsets = group.order * torch.arange(n // group.order)[:, None]
    pushes = [(offsets + group.multiplication[g]).flatten() for g in range(group.order)]
    output_pushes = [owners[p[representatives]] for p in pushes]
    closed = all(torch.equal(owners[p], q[owners]) for p, q in zip(pushes, output_pushes))
    # U^dagger rho U is only a candidate action until closure is established.
    actions = [mean @ u[p.argsort()] for p in pushes]
    result = dict(
        input_coordinates=n,
        output_coordinates=k,
        partition_closed=closed,
        exact_mean_max_error=float((m - mean).abs().max()),
        copying_pseudoinverse_max_error=float((m.T / m.square().sum(1) - u).abs().max()),
        merge_unmerge_identity_max_error=float((m @ u - torch.eye(k)).abs().max()),
        unmerge_intertwiner_max_error=max(
            float((u[p.argsort()] - u @ a).abs().max()) for p, a in zip(pushes, actions)
        ),
        merge_intertwiner_max_error=max(
            float((m[:, p] - a @ m).abs().max()) for p, a in zip(pushes, actions)
        ),
        group_law_exact=None,
        output_orbit_sizes=None,
        fiber_action_kernel=None,
        regular_weight_sharing=None,
    )
    if not closed:
        return result
    result["group_law_exact"] = all(
        torch.equal(output_pushes[g][output_pushes[h]], output_pushes[group.multiply(g, h)])
        for g in range(group.order)
        for h in range(group.order)
    )
    result["fiber_action_kernel"] = [
        g for g, p in enumerate(output_pushes) if torch.equal(p, torch.arange(k))
    ]
    remaining, orbits = set(range(k)), []
    while remaining:
        representative = min(remaining)
        orbit = sorted({int(p[representative]) for p in output_pushes})
        remaining.difference_update(orbit)
        stabilizer = [
            g for g, p in enumerate(output_pushes) if int(p[representative]) == representative
        ]
        orbits.append(dict(representative=representative, members=orbit, stabilizer=stabilizer))
    result["output_orbit_sizes"] = [len(o["members"]) for o in orbits]
    result["output_orbits"] = orbits
    result["representative_row_generation_max_error"] = max(
        float(
            (
                m[int(output_pushes[g][o["representative"]])]
                - m[o["representative"], pushes[g].argsort()]
            )
            .abs()
            .max()
        )
        for o in orbits
        for g in range(group.order)
    )
    result["stabilizer_row_invariance_max_error"] = max(
        float((m[o["representative"], pushes[g]] - m[o["representative"]]).abs().max())
        for o in orbits
        for g in o["stabilizer"]
    )
    if all(len(o["members"]) == group.order for o in orbits):
        order = [int(p[o["representative"]]) for o in orbits for p in output_pushes]
        # Field-major source order is already canonical; only output rows move.
        blocks = m[order].reshape(-1, group.order, n // group.order, group.order)
        expected = torch.stack(
            [blocks[:, 0, :, group.multiplication[group.inverse(g)]] for g in range(group.order)],
            1,
        )
        result["regular_weight_sharing"] = dict(
            applicable=True,
            merge_max_error=float((blocks - expected).abs().max()),
            output_reordering=order,
        )
        blocks = u[:, order].reshape(n // group.order, group.order, -1, group.order)
        expected = torch.stack(
            [blocks[:, 0, :, group.multiplication[group.inverse(g)]] for g in range(group.order)],
            1,
        )
        result["regular_weight_sharing"]["unmerge_max_error"] = float(
            (blocks - expected).abs().max()
        )
    else:
        result["regular_weight_sharing"] = dict(
            applicable=False,
            reason="output contains nonregular orbits; use induced action",
        )
    return result


def audit_saved_maps(study_root, output, group_name, replicates):
    """Structural audit of existing maps; no fitting, source forward or GPU work."""
    from collections import Counter
    from common.runtime import write_json
    from training.planar.runtime import checkpoint_sha256

    rows, files = [], {}
    for pair in replicates:
        directory = study_root / "merging" / f"pair_{pair}" / f"pair_{pair}"
        variants = {}
        for method in ("official_scalar", "phase_blind_fields", "group_aware"):
            path = directory / f"{method}_beta1.0_maps.pt"
            variants[method] = load_orbit_maps(path)
            files[str(path)] = checkpoint_sha256(path)
        for name in ("reconstruction", "scalar_ward"):
            path = study_root / name / f"pair_{pair}" / "maps.pt"
            if not path.exists() and name == "scalar_ward" and "ward_scalar" in variants:
                continue
            stored = load_orbit_maps(path)
            for method in variants.keys() & stored.keys():
                if len(variants[method]) != len(stored[method]) or any(
                    not torch.equal(a[key], b[key])
                    for a, b in zip(variants[method], stored[method])
                    for key in ("merge", "unmerge")
                ):
                    raise ValueError("Saved reference maps disagree between audit inputs")
            variants.update(stored)
            files[str(path)] = checkpoint_sha256(path)
        for method, maps in variants.items():
            for layer, mapping in enumerate(maps[:6], 1):
                row = audit_partition_map(mapping["merge"], mapping["unmerge"], group_name)
                rows.append(dict(replicate=pair, method=method, layer=layer, **row))
    summary = []
    for method in sorted({r["method"] for r in rows}):
        selected = [r for r in rows if r["method"] == method]
        entry = dict(
            method=method,
            maps=len(selected),
            closed=sum(r["partition_closed"] for r in selected),
            max_merge_residual=max(r["merge_intertwiner_max_error"] for r in selected),
            max_unmerge_residual=max(r["unmerge_intertwiner_max_error"] for r in selected),
            max_pseudoinverse_error=max(r["copying_pseudoinverse_max_error"] for r in selected),
            regular_maps=sum(
                bool(r["regular_weight_sharing"] and r["regular_weight_sharing"]["applicable"])
                for r in selected
            ),
            orbit_counts=dict(
                Counter(s for r in selected for s in (r["output_orbit_sizes"] or []))
            ),
        )
        if method not in ("official_scalar", "ward_scalar"):
            if entry["closed"] != len(selected) or any(
                r["group_law_exact"] is not True for r in selected
            ):
                raise AssertionError(f"Structured map failed exact closure/group law: {method}")
            if max(entry["max_merge_residual"], entry["max_unmerge_residual"]) > 1e-6:
                raise AssertionError(f"Structured map failed intertwining: {method}")
            if any(
                r["regular_weight_sharing"]["applicable"]
                and max(
                    r["regular_weight_sharing"]["merge_max_error"],
                    r["regular_weight_sharing"]["unmerge_max_error"],
                )
                > 1e-6
                for r in selected
            ):
                raise AssertionError(f"Regular map failed canonical weight sharing: {method}")
        summary.append(entry)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "audit.json",
        dict(group=group_name, files_sha256=files, rows=rows, summary=summary),
    )
    lines = [
        "# Saved merge-map structural audit",
        "",
        f"Group: {group_name}; {len(replicates)} source pairs; first six interfaces; baseline beta=1. No fitting or new inference.",
        "",
        "| Method | Closed maps | Regular outputs | Max M intertwiner error | Max U intertwiner error |",
        "|---|---:|---:|---:|---:|",
    ]
    for entry in summary:
        lines.append(
            f"| {entry['method']} | {entry['closed']}/{entry['maps']} | {entry['regular_maps']}/{entry['maps']} | {entry['max_merge_residual']:.3e} | {entry['max_unmerge_residual']:.3e} |"
        )
    lines += [
        "",
        "Regular weight sharing is checked after canonical output-orbit reordering. Mixed outputs use their actual induced action. Failed scalar closure is an unconstrained control result. Pseudoinverse/mean errors are reported separately from equivariance.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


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


def scalar_ward(correlation, target):
    """The same standardized Ward objective, with unrestricted pair merges."""
    products = correlation.detach().double().cpu().numpy().copy()
    width = len(products)
    if products.shape != (width, width) or not 0 < target <= width:
        raise ValueError("Expected a square correlation matrix and valid target")
    clusters = [np.array([i]) for i in range(width)]
    history = []
    while len(clusters) > target:
        sizes = np.array([len(c) for c in clusters])
        diagonal = np.diag(products)
        # E_after - E_before for joining two cluster centroids.
        loss = (diagonal / sizes)[:, None] + (diagonal / sizes)[None, :]
        loss -= (diagonal[:, None] + diagonal[None, :] + 2 * products) / (
            sizes[:, None] + sizes[None, :]
        )
        lefts, rights = np.triu_indices(len(clusters), 1)
        selected = np.argmin(loss[lefts, rights])
        left, right = int(lefts[selected]), int(rights[selected])
        history.append(
            dict(
                delta_standardized_sse=float(loss[left, right]),
                coordinate_reduction=1,
                left=clusters[left].tolist(),
                right=clusters[right].tolist(),
            )
        )
        clusters[left] = np.concatenate((clusters[left], clusters[right]))
        clusters.pop(right)
        products[left, :] += products[right, :]
        products[:, left] += products[:, right]
        keep = np.arange(len(products)) != right
        products = products[np.ix_(keep, keep)]
    u = torch.zeros(width, target)
    for k, members in enumerate(clusters):
        u[members, k] = 1
    m = (u / u.sum(0, keepdim=True)).T
    return ZipMap(
        m,
        u,
        dict(
            matcher="unrestricted scalar Ward",
            objective="increase in standardized reconstruction SSE per removed coordinate",
            cluster_sizes=[len(c) for c in clusters],
            history=history,
        ),
    )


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


def dense_map_checks(merge, unmerge, actions, group_name):
    """Check dense maps against an explicitly assigned output permutation action."""
    group = planar_group(group_name)
    m, u, a = merge.double().cpu(), unmerge.double().cpu(), actions.double().cpu()
    if a.shape != (group.order, len(m), len(m)):
        raise ValueError("Expected one output action for every group element")
    torch.testing.assert_close(a, a.round(), atol=1e-12, rtol=0)
    if (
        a.min() < 0
        or not torch.allclose(a.sum(1), torch.ones(group.order, len(m), dtype=a.dtype))
        or not torch.allclose(a.sum(2), torch.ones(group.order, len(m), dtype=a.dtype))
    ):
        raise ValueError("Dense-map adapter requires permutation output actions")
    residual = 0.0
    for g in range(group.order):
        rho = torch.kron(
            torch.eye(m.shape[1] // group.order), group.left_regular_matrix(g)
        ).double()
        residual = max(
            residual,
            float((m @ rho - a[g] @ m).abs().max()),
            float((rho @ u - u @ a[g]).abs().max()),
        )
        for h in range(group.order):
            torch.testing.assert_close(a[g] @ a[h], a[group.multiply(g, h)], atol=1e-12, rtol=0)
    result = dict(
        intertwiner_max_error=residual,
        merge_unmerge_identity_max_error=float((m @ u - torch.eye(len(m))).abs().max()),
        pseudoinverse_max_error=float((torch.linalg.pinv(m, rtol=1e-12) - u).abs().max()),
    )
    if not all(torch.isfinite(t).all() for t in (m, u, a)) or residual > 2e-6:
        raise AssertionError(f"Dense map does not intertwine assigned actions: {result}")
    if result["merge_unmerge_identity_max_error"] > 2e-5:
        raise AssertionError(f"Dense map lost full row rank: {result}")
    return result


def fit_equivariant_decoder(record, reference, group_name, strength=1.0, ridge=1e-4):
    """Fit a dense decoder while anchoring coordinates to frozen cluster means.

    Q is the group-averaged, uncentered calibration second moment. For the
    original mean/copy maps M0,U0 and P0=U0 M0, solve
        D = U0 + t (I-P0) Q M0^T (M0 Q M0^T + lambda I)^-1.
    Thus M0 D=I, D intertwines the SAME output action, and M=D^dagger.
    This fits residual reconstruction, not task labels or network parameters.
    """
    from common.reconstruction import fit_decoder, reconstruction_error

    group = planar_group(group_name)
    u0 = reference.unmerge.double().cpu()
    actions = quotient_actions(u0, group_name)
    m0 = (u0 / u0.sum(0)).T
    q_raw = record["product"].double().cpu() / record["count"]
    n, k = u0.shape
    if q_raw.shape != (n, n):
        raise ValueError("Calibration moment shape differs from frozen maps")
    offsets = group.order * torch.arange(n // group.order)[:, None]
    pulls = [(offsets + group.left_action_indices(g)).flatten() for g in range(group.order)]
    q = sum(q_raw[p][:, p] for p in pulls) / group.order
    m, u, fitted = fit_decoder(q, u0, strength, ridge)
    checks = dense_map_checks(m.float(), u.float(), actions, group_name)
    metadata = dict(
        matcher="anchored equivariant residual regression",
        strength=strength,
        relative_ridge=ridge,
        absolute_ridge=fitted["absolute_ridge"],
        output_action="frozen mixed Ward",
        objective="uncentered raw-activation reconstruction; group-averaged second moments",
        baseline_group_reconstruction_mse_ratio=fitted["baseline_reconstruction_mse_ratio"],
        fitted_group_reconstruction_mse_ratio=fitted["fitted_reconstruction_mse_ratio"],
        baseline_raw_reconstruction_mse_ratio=reconstruction_error(q_raw, m0, u0),
        fitted_raw_reconstruction_mse_ratio=reconstruction_error(q_raw, m, u),
        anchored_decoder_mse_ratio=fitted["anchored_decoder_mse_ratio"],
        decoder_condition_number=fitted["decoder_condition_number"],
        moment_symmetrization_relative_norm=float(
            (q - q_raw).norm() / q_raw.norm().clamp_min(1e-30)
        ),
        **checks,
    )
    return ZipMap(m.float(), u.float(), metadata)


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


def mixed_orbit_prefix(sources, maps, depth, actions=None, normalization_maps=None):
    # Construction first uses scalar-shaped BN vectors; replace them with
    # strictly orbit-tied normalization, including the retained source suffixes.
    order = sources[0].group_order
    group_name = {4: "C4", 8: "D4"}[order]
    model = PrefixTaskMerge(sources, maps, depth, normalization_maps=normalization_maps)
    for index in range(depth):
        action = (
            actions[index]
            if actions is not None
            else (
                quotient_action(maps[index].unmerge)
                if order == 4
                else quotient_actions(maps[index].unmerge, group_name)
            )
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
        from experiments.planar.task_study import apply_block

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


def shared_reference_row(directory, method, nodes):
    """Read either generation of saved diagnostics without selecting projections."""
    import json

    rows = json.loads((directory / "results.json").read_text())
    matches = [
        r
        for r in rows
        if r.get("method") == method
        and r.get("kind") == "shared"
        and (
            r.get("nodes") == list(nodes)
            if "nodes" in r
            else r.get("prefix_depth") == max(nodes) + 1
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one saved shared control for {method}, nodes={nodes}: {directory}"
        )
    return matches[0]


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
    ward_methods=None,
):
    """Audit one pair and compare regular-only/mixed-orbit restrictions separately."""
    import json
    import time
    from pathlib import Path
    from torch.utils.data import Subset
    from common.runtime import save_checkpoint, seed_everything, write_json
    from experiments.planar import task_study as study
    from experiments.planar.study import canonical_state
    from experiments.planar.zipit_eq import expand_equivariant_model

    if output.exists():
        raise FileExistsError(f"Choose a fresh diagnostic directory: {output}")
    output.mkdir(parents=True)
    training, settings = config["training"], config["merging"]
    selected_methods = tuple(ward_methods or ("orbit_ward_regular", "orbit_ward_mixed"))
    if len(set(selected_methods)) != len(selected_methods) or set(selected_methods) - {
        "ward_scalar",
        "orbit_ward_regular",
        "orbit_ward_mixed",
        "orbit_fit_half",
        "orbit_fit_full",
    }:
        raise ValueError("Select distinct known Ward methods")
    group = planar_group(training.get("group", "C4"))
    depths = [2] if depths is None else list(depths)
    if not depths or len(set(depths)) != len(depths) or any(d not in range(1, 7) for d in depths):
        raise ValueError("Select distinct prefix depths in 1..6")
    if not replication and depths != [2]:
        raise ValueError("Custom prefix depths require replication mode")
    max_depth = max(depths) if replication else 2
    fitted = any(method.startswith("orbit_fit_") for method in selected_methods)
    if fitted and (reference is None or max_depth > 5):
        raise ValueError(
            "Dense reconstruction fitting requires frozen reference maps and depth <=5"
        )
    saved_controls = (
        {
            depth: shared_reference_row(reference, "orbit_ward_mixed", range(depth))
            for depth in depths
        }
        if fitted
        else {}
    )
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
    if "ward_scalar" in selected_methods:
        fixtures = study.automatic_duplicate_audit(
            stats, 0, [None], group.name, matching=scalar_ward
        )
        write_json(
            output / "scalar_duplicate_checks.json",
            dict(fixtures=fixtures, all_passed=all(r["recovery_passed"] for r in fixtures)),
        )
    cached = None
    if reference is not None:
        ref_protocol = json.loads((reference / "protocol.json").read_text())
        if (
            ref_protocol["sources"] != sources
            or ref_protocol["calibration_indices"] != indices
            or not study.same_training_recipe(ref_protocol["config"]["training"], training)
            or ref_protocol["config"]["merging"] != settings
        ):
            raise ValueError("Reference maps use different sources, settings or calibration data")
        cached = load_orbit_maps(reference / "maps.pt")
    fixed_maps, fixed_actions = None, None
    if fitted:
        fixed_maps = [
            ZipMap(item["merge"], item["unmerge"], item["metadata"])
            for item in cached["orbit_ward_mixed"][:max_depth]
        ]
        fixed_actions = [quotient_actions(mapping.unmerge, group.name) for mapping in fixed_maps]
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
    for method in selected_methods:
        regular_only = method == "orbit_ward_regular"
        maps = []
        for index, record in enumerate(stats[:max_depth]):
            if method.startswith("orbit_fit_"):
                mapping = fit_equivariant_decoder(
                    record,
                    fixed_maps[index],
                    group.name,
                    strength=0.5 if method == "orbit_fit_half" else 1.0,
                )
                maps.append(mapping)
                print(f"{method} layer {index+1}: {mapping.metadata}", flush=True)
                continue
            if cached is not None and method in cached and index < len(cached[method]):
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
            mapping = (
                scalar_ward(correlation, len(correlation) // 2)
                if method == "ward_scalar"
                else orbit_ward(correlation, len(correlation) // 2, regular_only, group.name)
            )
            mapping.metadata["seconds"] = time.perf_counter() - started
            maps.append(mapping)
            print(
                f'{method} layer {index+1}: orbits={mapping.metadata.get("orbit_sizes", "unconstrained")}',
                flush=True,
            )
        variants[method] = maps
    for method, maps in variants.items():
        for index, mapping in enumerate(maps[:max_depth]):
            m, u = mapping.merge.double(), mapping.unmerge.double()
            moment = stats[index]["product"] / stats[index]["count"]
            error = u @ m - torch.eye(len(u), dtype=torch.float64)
            rms = float(((error @ moment @ error.T).trace() / moment.trace()).clamp_min(0).sqrt())
            if method.startswith("orbit_fit_"):
                audit.append(
                    dict(
                        method=method,
                        layer=index + 1,
                        activation_reconstruction_rms=rms,
                        metadata=mapping.metadata,
                        **dense_map_checks(m, u, fixed_actions[index], group.name),
                    )
                )
                continue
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
        ward_methods=selected_methods,
        reference_maps=str(reference.resolve()) if reference is not None else None,
        reference_maps_sha256=(
            study.checkpoint_sha256(reference / "maps.pt") if reference is not None else None
        ),
        fitted_maps_policy=(
            "raw uncentered residual regression, relative ridge 1e-4, strengths .5/1; "
            "frozen mixed output actions, baseline BN affine initialization; no labels or gradients"
            if fitted
            else None
        ),
        objective=(
            "fixed-action raw reconstruction fitting; frozen mixed Ward control"
            if fitted
            else "same standardized Ward increment per removed coordinate for all requested variants"
        ),
        test_evaluated=False,
        code_sha256=study.checkpoint_sha256(Path(__file__).resolve()),
        reconstruction_code_sha256=(
            study.checkpoint_sha256(study.ROOT / "common/reconstruction.py") if fitted else None
        ),
    )
    write_json(output / "protocol.json", protocol)
    torch.save(
        {
            key: [
                dict(
                    merge=m.merge,
                    unmerge=m.unmerge,
                    metadata=m.metadata,
                    output_actions=fixed_actions[i] if key.startswith("orbit_fit_") else None,
                )
                for i, m in enumerate(maps)
            ]
            for key, maps in variants.items()
        },
        output / "maps.pt",
    )

    def build(method, kind, nodes, maps):
        base = (
            scalar
            if method in ("official_scalar", "ward_scalar") or method.startswith("orbit_ward")
            else tied
        )
        if kind == "projection":
            return ProjectedSources(base, maps, nodes).to(device)
        depth = max(nodes) + 1
        if method.startswith("orbit_fit_"):
            return mixed_orbit_prefix(
                scalar, maps, depth, actions=fixed_actions, normalization_maps=fixed_maps
            ).to(device)
        if method.startswith("orbit_ward"):
            return mixed_orbit_prefix(scalar, maps, depth).to(device)
        # Current group maps have regular fields; rebuild with exact orbit-tied
        # BN using their induced action, which is functionally the same tying.
        return (
            mixed_orbit_prefix(scalar, maps, depth).to(device)
            if method not in ("official_scalar", "ward_scalar")
            else study.PrefixTaskMerge(base, maps, depth).to(device)
        )

    results = []
    for method, maps in variants.items():
        if replication and method not in selected_methods:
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
                    reference_features = restored.shared_features(images)
                    width = reference_features.shape[1]
                    errors = []
                    for g, (_, transform) in enumerate(study.symmetry_actions(group.name)):
                        if method in ("official_scalar", "ward_scalar"):
                            action = torch.kron(
                                torch.eye(width // group.order, device=device),
                                group.left_regular_matrix(g).to(device),
                            )
                        else:
                            action = (
                                fixed_actions[max(nodes)][g]
                                if method.startswith("orbit_fit_")
                                else quotient_action(maps[max(nodes)].unmerge, g, group.name)
                            ).to(device)
                        expected = torch.einsum(
                            "ij,bjhw->bihw", action, transform(reference_features)
                        )
                        actual = restored.shared_features(transform(images))
                        errors.append(
                            float(
                                (actual - expected).square().mean().sqrt()
                                / expected.square().mean().sqrt().clamp_min(1e-12)
                            )
                        )
                    hidden = max(errors)
            if (
                method not in ("official_scalar", "ward_scalar")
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
            if fitted and method == "orbit_ward_mixed":
                saved = saved_controls[row["prefix_depth"]]
                if abs(saved["mean_task_accuracy"] - row["mean_task_accuracy"]) > 2e-4:
                    raise AssertionError("Failed to reproduce frozen mixed control")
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
        + (
            "Dense fits retain frozen output actions and baseline BN affine initialization; maps use raw training-moment regression, ridge 1e-4, strengths .5/1. "
            if fitted
            else ""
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
        "Interfaces are zero-based convolution indices. Quotient actions, coordinate clusters and reconstruction errors are in map_audit.json. Structured Ward variants tie normalization over actual action orbits. ward_scalar uses independent scalar BN and has no equivariance guarantee; its hidden error uses the canonical regular action and its induced-action residual is audited separately. At depth six copying precedes original group pooling/readouts. No map is pushed through ReLU as an exact identity. These are lossy models.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(output / "complete.json", dict(rows=len(results), test_evaluated=False))


def fitted_pair_inputs(study_root, pair):
    """Resolve saved inputs across the earlier and current study layouts."""
    baselines = [
        study_root / "merging" / f"pair_{pair}",
        (
            study_root / "merging"
            if pair == 0
            else study_root / "merging_5pairs/pair_runs" / f"pair_{pair}"
        ),
    ]
    references = [
        study_root / "reconstruction" / f"pair_{pair}",
        (
            study_root / "weak_pair_orbits"
            if pair == 1
            else study_root / "orbit_replication" / f"pair_{pair}"
        ),
    ]
    baseline = next((p for p in baselines if (p / "protocol.json").exists()), baselines[0])
    reference = next((p for p in references if (p / "protocol.json").exists()), references[0])
    return baseline, reference


def summarize_fitted_maps(config, study_root, directories, output, replicates):
    """Aggregate the prespecified dense-map experiment and saved scalar controls."""
    import json
    import statistics
    from scipy.stats import t
    from common.runtime import write_json
    from experiments.planar.task_study import same_training_recipe

    methods = {"orbit_ward_mixed", "orbit_fit_half", "orbit_fit_full"}
    rows, seen = [], set()
    for directory in directories:
        protocol = json.loads((directory / "protocol.json").read_text())
        complete = json.loads((directory / "complete.json").read_text())
        pair = protocol["replicate"]
        if pair in seen or pair not in replicates or complete["test_evaluated"]:
            raise ValueError("Duplicate, unknown or test-evaluated fitted pair")
        if not same_training_recipe(protocol["config"]["training"], config["training"]):
            raise ValueError("Fitted source training recipe differs")
        if protocol["config"]["merging"] != config["merging"] or not protocol.get(
            "fitted_maps_policy"
        ):
            raise ValueError("Fitted merge protocol differs")
        from training.planar.runtime import checkpoint_sha256

        baseline, reference_path = fitted_pair_inputs(study_root, pair)
        if checkpoint_sha256(reference_path / "maps.pt") != protocol["reference_maps_sha256"]:
            raise ValueError("Frozen reference maps changed after fitting")
        base_protocol = json.loads((baseline / "protocol.json").read_text())
        sources = json.loads((baseline / f"pair_{pair}" / "sources.json").read_text())
        if protocol["calibration_indices"] != base_protocol["calibration_indices"] or [
            s["sha256"] for s in sources
        ] != [s["sha256"] for s in protocol["sources"]]:
            raise ValueError("Fitted candidate source hashes or calibration differ")
        values = json.loads((directory / "results.json").read_text())
        if {(r["method"], r["prefix_depth"]) for r in values} != {(m, 2) for m in methods} or len(
            values
        ) != 3:
            raise ValueError("Expected three fixed depth-two candidates")
        if any(not r["strict_reload_passed"] or r["retained_source_prefixes"] for r in values):
            raise ValueError("Expected strict-reloaded actual shared models")
        rows.extend(dict(r, replicate=pair) for r in values)
        original = json.loads((baseline / "results.json").read_text())
        for candidate in ("unmerged_pair", "official_scalar_beta1.0_depth2"):
            rows.append(next(r for r in original if r["candidate"] == candidate))
        for scalar in (
            study_root / "scalar_ward" / f"pair_{pair}" / "results.json",
            reference_path / "results.json",
        ):
            if not scalar.exists():
                continue
            values = [
                r
                for r in json.loads(scalar.read_text())
                if r["method"] == "ward_scalar" and r["prefix_depth"] == 2
            ]
            if values:
                rows.append(dict(values[0], replicate=pair))
                break
        seen.add(pair)
    if seen != set(replicates):
        raise ValueError("Missing fitted source pair")
    metrics = ("task_a_accuracy", "task_b_accuracy", "mean_task_accuracy", "joint_accuracy")
    summary, contrasts = [], []
    reference = {r["replicate"]: r for r in rows if r["method"] == "orbit_ward_mixed"}
    for method in sorted({r["method"] for r in rows}):
        values = [r for r in rows if r["method"] == method]
        if len(values) != len(replicates):
            raise ValueError("Unequal fitted candidate coverage")
        summary.append(
            dict(
                method=method,
                pairs=len(values),
                max_invariance_mse=max(r["mean_invariance_error"] for r in values),
                **{
                    k: dict(
                        mean=statistics.mean(r[k] for r in values),
                        sd=statistics.stdev(r[k] for r in values) if len(values) > 1 else 0.0,
                    )
                    for k in metrics
                },
            )
        )
        if method.startswith("orbit_fit_"):
            delta = [
                100 * (r["mean_task_accuracy"] - reference[r["replicate"]]["mean_task_accuracy"])
                for r in values
            ]
            mu = statistics.mean(delta)
            radius = (
                float(t.ppf(0.975, len(delta) - 1) * statistics.stdev(delta) / np.sqrt(len(delta)))
                if len(delta) > 1
                else None
            )
            contrasts.append(
                dict(
                    method=method,
                    baseline="orbit_ward_mixed",
                    mean_delta_pp=mu,
                    wins=sum(d > 0 for d in delta),
                    ci95_pp=[mu - radius, mu + radius] if radius is not None else None,
                    pair_deltas_pp=delta,
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "results.json", rows)
    write_json(
        output / "summary.json",
        dict(
            summary=summary,
            paired_differences=contrasts,
            validation_only=True,
            independent_test_evaluated=False,
        ),
    )
    lines = [
        "# Fixed-action dense reconstruction maps",
        "",
        f"{config['training'].get('group', 'C4')} {config['training'].get('dataset', 'mnist')}; two shared convolutions; validation only. Sources, widths, output actions and BN affine initialization are fixed. No gradient training or validation tuning.",
        "",
        "| Method | Task A | Task B | Task mean +/- SD | Joint +/- SD | Max invariance MSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['method']} | {100*r['task_a_accuracy']['mean']:.2f}% | {100*r['task_b_accuracy']['mean']:.2f}% | {100*r['mean_task_accuracy']['mean']:.2f} +/- {100*r['mean_task_accuracy']['sd']:.2f}% | {100*r['joint_accuracy']['mean']:.2f} +/- {100*r['joint_accuracy']['sd']:.2f}% | {r['max_invariance_mse']:.2e} |"
        )
    lines += [
        "",
        "Paired differences against equal averaging; 95% Student-t intervals describe seed variability on the fixed split.",
        "",
        *[
            f"- {r['method']}: {r['mean_delta_pp']:+.2f} pp, CI {r['ci95_pp']}, wins {r['wins']}/{len(replicates)}"
            for r in contrasts
        ],
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(
        output / "complete.json", dict(pairs=len(seen), rows=len(rows), test_evaluated=False)
    )
