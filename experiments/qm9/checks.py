"""Synthetic CPU checks for training, coordinate adapters, and shared-prefix merging."""

import copy
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from torch_geometric.data import Batch, Data, InMemoryDataset
from runtime import ROOT, qm9, symmetry
import matching as merge
from matching import construct, matching_tables
from coordinate_maps import (
    identity,
    random_fields,
    apply_map,
    transport_linear,
    transport_model,
    random_model_coordinates,
)
from multitask_model import MultiTaskModel, save_bundle, load_bundle
from platonic_transformers.utils.config_loader import load_config
from platonic_transformers.models.platoformer.groups import PLATONIC_GROUPS
from platonic_transformers.models.platoformer.linear import PlatonicLinear


def fixture():
    generator = torch.Generator().manual_seed(123)
    graphs = []
    for index in range(20):
        atoms = 3 + index % 4
        x = torch.zeros(atoms, 11)
        x[:, 0] = 1
        graphs.append(
            Data(
                x=x,
                pos=torch.randn(atoms, 3, generator=generator),
                y=torch.arange(19).float().reshape(1, -1) + index,
            )
        )
    dataset = InMemoryDataset()
    dataset.data, dataset.slices = dataset.collate(graphs)
    return dataset


def check_training():
    torch.set_num_threads(2)
    config = load_config(ROOT / "configs/qm9/smoke.yaml")
    config.dataset.num_splits = [12, 4, 4]
    with tempfile.TemporaryDirectory(prefix="qm9-training-check-") as directory:
        config.system.output_dir = directory
        with (
            patch.object(qm9, "QM9", side_effect=lambda **kwargs: fixture()),
            patch.object(qm9.QM9Model, "test_step", side_effect=AssertionError("Test data used")),
        ):
            qm9.main(config)
            complete = json.loads(Path(directory, "complete.json").read_text())
            checkpoint = complete["best_checkpoint"]
            model = qm9.QM9Model.load_from_checkpoint(checkpoint, weights_only=False)
            assert model.strict_loading
            assert "avg_num_nodes" in model.state_dict()
            with np.load(Path(directory, "split_indices.npz")) as splits:
                expected = np.random.RandomState(42).permutation(20)
                np.testing.assert_array_equal(splits["train"], expected[:12])
                np.testing.assert_array_equal(splits["val"], expected[12:16])
                np.testing.assert_array_equal(splits["test"], expected[16:])
                targets = torch.tensor(expected[:12] + 1, dtype=torch.float32)  # alpha column
                torch.testing.assert_close(model.shift, targets.mean())
                torch.testing.assert_close(model.scale, targets.std(unbiased=False))
            _, validation, _ = qm9.load_data(config)
            batch = next(iter(validation))
            model.eval()
            with torch.no_grad():
                predictions = model(batch)
            assert torch.isfinite(predictions).all()
            reloaded = qm9.QM9Model.load_from_checkpoint(checkpoint, weights_only=False).eval()
            with torch.no_grad():
                torch.testing.assert_close(predictions, reloaded(batch), rtol=0, atol=0)
            try:
                qm9.main(config)
            except FileExistsError:
                pass
            else:
                raise AssertionError("Existing run was overwritten")
            config.testing.resume_ckpt = complete["last_checkpoint"]
            qm9.main(config)
    print(
        "PASS: train/validation, fixed splits, training-only statistics, strict reload, "
        "identical predictions, overwrite protection, explicit resume, no test evaluation"
    )


def check_coordinates():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    config = load_config(ROOT / "configs/qm9/pilot.yaml")
    model = qm9.QM9Model(config).eval()
    generator = torch.Generator().manual_seed(29)
    graphs = []
    for atoms in (4, 6):
        x = torch.randn(atoms, 11, generator=generator)
        x[:, :5] = 0
        x[:, 0] = 1
        graphs.append(Data(x=x, pos=torch.randn(atoms, 3, generator=generator)))
    batch = Batch.from_data_list(graphs)
    with torch.no_grad():
        reference = model(batch)
    group = model.net.group
    errors = []
    linear_errors = []
    norm_errors = []
    for seed in (2, 7, 19):
        rng = torch.Generator().manual_seed(seed)
        # Check the convolution-kernel transport independently of the full network.
        layer = copy.deepcopy(model.net.layers[0].linear1)
        source = copy.deepcopy(layer)
        input_plan = random_fields(layer.in_channels, group.G, rng)
        output_plan = random_fields(layer.out_channels, group.G, rng)
        transport_linear(layer, input_plan, output_plan)
        x = torch.randn(5, layer.in_features, generator=rng)
        with torch.no_grad():
            expected = apply_map(source(x), output_plan, group)
            actual = layer(apply_map(x, input_plan, group))
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
        linear_errors.append(float((actual - expected).abs().max()))
        aligned = copy.deepcopy(model)
        random_model_coordinates(aligned, rng)
        with torch.no_grad():
            actual = aligned(batch)
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-5)
        errors.append(float((actual - reference).abs().max()))
        # A field-dependent frame shift is an intertwiner but does not commute with LN.
        norm = model.net.layers[0].norm1
        channels = model.net.hidden_dim // group.G
        bad = torch.arange(channels), torch.arange(channels) % group.G
        with torch.no_grad():
            norm_x = lambda z: norm(z.unflatten(-1, (group.G, channels))).flatten(-2)
            x = torch.randn(5, group.G * channels, generator=rng)
            discrepancy = (
                (norm_x(apply_map(x, bad, group)) - apply_map(norm_x(x), bad, group)).abs().max()
            )
        assert discrepancy > 0.1
        norm_errors.append(float(discrepancy))
    report = {
        "group_order": group.G,
        "random_gauges_checked": len(errors),
        "max_linear_transport_error": max(linear_errors),
        "max_full_model_prediction_error": max(errors),
        "min_forbidden_layernorm_discrepancy": min(norm_errors),
        "scope": "Sufficient coordinate family; fresh synthetic model, CPU float32, no checkpoints changed.",
    }
    print(json.dumps(report, indent=2))
    print("PASS: kernel closure, full-model coordinate invariance, LayerNorm counterexample")


def check_merging():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    group = PLATONIC_GROUPS["octahedron"]
    assert merge.identity_element(group) == 0
    width, inputs = 4, 2
    x = torch.randn(32, group.G, width)
    plan = torch.tensor([2, 0, 3, 1]), torch.tensor([3, 7, 9, 12])
    y = apply_map(x.flatten(-2), plan, group).unflatten(-1, (group.G, width))
    corr = merge.correlations(x, y, group, "cpu")
    recovered, _ = merge.field_assignment(corr, list(range(group.G)))
    torch.testing.assert_close(
        apply_map(y.flatten(-2), recovered, group), x.flatten(-2), atol=0, rtol=0
    )
    combined = merge.correlations(x, y, group, "cpu", combined=True)
    clusters, _ = merge.zip_clusters(combined, group)
    observations = torch.cat((x, y), -1)
    for members in clusters:
        aligned = [
            observations[:, group.cayley_table[:, q], source] for source, q in members.items()
        ]
        for value in aligned[1:]:
            torch.testing.assert_close(value, aligned[0], atol=0, rtol=0)
    # Width snapshots must belong to one nested path, preserving relative phases.
    from coordinate_maps import FieldMap, AffineFieldProjection

    q, j = np.unravel_index(combined[:, 0, width:].argmax(), combined[:, 0, width:].shape)
    requested = [2 * width, 2 * width - 1, 2 * width - 2, width]
    final, path = merge.zip_clusters(
        combined,
        group,
        alpha=0.3,
        beta=1.0,
        target_widths=requested,
        first_pair={"members": [0, width + int(j)], "phase": int(q)},
    )
    assert path["snapshots"][width]["clusters"] == final
    previous_clusters = None
    previous_projection = None
    pair_values = [x.flatten(-2), y.flatten(-2)]
    arbitrary_values = [torch.randn_like(value) for value in pair_values]
    field_statistics = torch.cat((x, y), -1).double()
    means, scales = field_statistics.mean((0, 1)), field_statistics.std((0, 1), unbiased=False)
    previous_affine_projection = None
    for remaining in requested:
        clusters_at_width = path["snapshots"][remaining]["clusters"]
        assert len(clusters_at_width) == remaining
        assert sorted(s for c in clusters_at_width for s in c) == list(range(2 * width))
        if previous_clusters is not None:
            assert all(
                any(set(old).issubset(new) for new in clusters_at_width)
                for old in previous_clusters
            )
        mapping = FieldMap(group, width, clusters_at_width)
        projected = mapping.project(*pair_values)
        # The fixture has an exact field-permutation/right-shift correspondence.
        for a, b in zip(projected, pair_values):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        arbitrary_projection = mapping.project(*arbitrary_values)
        if previous_projection is not None:
            nested = mapping.project(*previous_projection)
            for a, b in zip(nested, arbitrary_projection):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
        affine = AffineFieldProjection(group, width, clusters_at_width, means, scales, "both")
        affine_projection = affine.project(*arbitrary_values)
        if previous_affine_projection is not None:
            for a, b in zip(affine.project(*previous_affine_projection), affine_projection):
                torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-6)
        previous_affine_projection = affine_projection
        previous_clusters, previous_projection = clusters_at_width, arbitrary_projection
    print(
        "PASS: seeded nested width path, complete partitions, consistent phases, all intermediate widths and unchanged exact-copy predictions"
    )
    # Perfect correlation can still imply poor raw-activation reconstruction.
    from coordinate_maps import FieldMap

    right = torch.randn(x.shape, generator=torch.Generator().manual_seed(39))
    right[..., 0] = 3 * x[..., 0] + 4
    candidates = merge.single_pair_candidates(x, right, group, "cpu", top_k=1)
    best = next(c for c in candidates if "cross_correlation_rank1" in c["labels"])
    assert best["members"] == [0, width]
    assert best["correlation"] > 0.99999
    assert abs(best["std_ratio_second_over_first"] - 3) < 1e-5
    assert max(best["selected_field_relative_rms_errors"]) > 1
    for candidate in candidates:
        spec = merge.single_pair_spec(width, group, candidate["members"], candidate["phase"])
        mapping = FieldMap(group, width, spec["clusters"])
        assert mapping.output_fields == 2 * width - 1
        values = [x.flatten(-2), right.flatten(-2)]
        compressed = mapping.merge(*values)
        projected = mapping.unmerge(compressed)
        torch.testing.assert_close(mapping.merge(*projected), compressed, atol=2e-6, rtol=2e-6)
        before, after = torch.cat((x, right), -1), torch.cat(
            [v.unflatten(-1, (group.G, width)) for v in projected], -1
        )
        untouched = [i for i in range(2 * width) if i not in candidate["members"]]
        torch.testing.assert_close(after[..., untouched], before[..., untouched], atol=0, rtol=0)
        for i, member in enumerate(candidate["members"]):
            empirical = (
                (after[..., member] - before[..., member]).square().mean()
                / before[..., member].square().mean()
            ).sqrt()
            torch.testing.assert_close(
                empirical,
                torch.tensor(candidate["selected_field_relative_rms_errors"][i]),
                atol=2e-6,
                rtol=2e-6,
            )
    # Fixed per-field affine conjugation is equivariant and recovers a perfect
    # affine match, including a nontrivial right shift in a noncommutative group.
    from coordinate_maps import AffineFieldProjection

    q = 9
    affine_right = right.clone()
    affine_right[..., 0] = 3 * x[:, group.cayley_table[:, group.inverse_indices[q]], 0] + 4
    observations = torch.cat((x, affine_right), -1).double()
    means, scales = observations.mean((0, 1)), observations.std((0, 1), unbiased=False)
    spec = merge.single_pair_spec(width, group, [0, width], q)
    inputs_pair = [x.flatten(-2), affine_right.flatten(-2)]
    for mode in ("raw", "mean", "scale", "both", "roundtrip"):
        mapping = AffineFieldProjection(group, width, spec["clusters"], means, scales, mode)
        projected = mapping.project(*inputs_pair)
        if mode in ("both", "roundtrip"):
            for actual, expected in zip(projected, inputs_pair):
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        elif mode == "raw":
            assert (projected[0] - inputs_pair[0]).abs().max() > 1
        repeated = mapping.project(*projected)
        for actual, expected in zip(repeated, projected):
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        for g in range(group.G):
            left_indices = group.cayley_table[group.inverse_indices[g], torch.arange(group.G)]

            def rotate(v):
                return v.unflatten(-1, (group.G, width))[:, left_indices, :].flatten(-2)

            actual = mapping.project(*(rotate(v) for v in inputs_pair))
            for a, b in zip(actual, projected):
                torch.testing.assert_close(a, rotate(b), atol=3e-6, rtol=3e-6)
    print(
        "PASS: fixed affine projection, exact affine-match recovery, roundtrip, idempotence, all 24 left actions with a nontrivial right shift"
    )
    # Include >2 members, within-source merging and arbitrary noncommuting shifts.
    clusters = [{0: 3, 5: 9, 6: 11}, {1: 7}, {2: 12, 4: 8}, {3: 4, 7: 2}]
    a = (
        PlatonicLinear(group.G * inputs, group.G * width, "octahedron"),
        PlatonicLinear(group.G * width, group.G * inputs, "octahedron"),
    )
    b = copy.deepcopy(a)
    for layer in b:
        layer.reset_parameters()
    first, second = copy.deepcopy(a)
    merge.zip_feedforward(first, second, a, b, clusters, group)
    m = torch.zeros(group.G * width, 2 * group.G * width)
    u = m.T.clone()
    for output, members in enumerate(clusters):
        for source, phase in members.items():
            origin, field = divmod(source, width)
            for g in range(group.G):
                h = int(group.cayley_table[g, phase])
                m[g * width + output, origin * group.G * width + h * width + field] = 1 / len(
                    members
                )
                u[origin * group.G * width + h * width + field, g * width + output] = 1
    torch.testing.assert_close(m @ u, torch.eye(group.G * width), atol=0, rtol=0)
    duplicate = torch.eye(group.G * inputs).repeat(2, 1)
    expected1 = m @ torch.block_diag(a[0].get_weight(), b[0].get_weight()) @ duplicate
    expected2 = duplicate.T / 2 @ torch.block_diag(a[1].get_weight(), b[1].get_weight()) @ u
    torch.testing.assert_close(first.get_weight(), expected1, atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(second.get_weight(), expected2, atol=2e-7, rtol=2e-6)
    print(
        "PASS: exact field matching, noncommutative cluster gauges, MU=I, native ZipIt weights vs explicit M/W/U"
    )


def check_multitask():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(61)
    config = load_config(ROOT / "configs/qm9/smoke.yaml")
    config.model.num_layers = 2
    a = qm9.QM9Model(config).eval()
    other_config = copy.deepcopy(config)
    other_config.dataset.target = "mu"
    b = qm9.QM9Model(other_config).eval()
    a.shift.fill_(7)
    a.scale.fill_(3)
    a.avg_num_nodes.fill_(5)
    b.shift.fill_(2)
    b.scale.fill_(0.5)
    b.avg_num_nodes.fill_(5)
    batch = Batch.from_data_list([fixture()[i] for i in (0, 1)])
    with torch.inference_mode():
        expected = torch.stack([a(batch) * a.scale + a.shift, b(batch) * b.scale + b.shift], -1)
        independent = MultiTaskModel([a, b], a, 0).eval()
        torch.testing.assert_close(independent(batch), expected, atol=3e-6, rtol=3e-6)
        # Identical backbones but different property heads: sharing loses nothing.
        b = copy.deepcopy(a)
        b.config.dataset.target = "mu"
        for module in b.net.scalar_readout:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        b.shift.fill_(-4)
        b.scale.fill_(2)
        shared = MultiTaskModel([a, b], merge.average(a, b), len(a.net.layers)).eval()
        expected = torch.stack([a(batch) * a.scale + a.shift, b(batch) * b.scale + b.shift], -1)
        calls = []
        handles = [
            layer.register_forward_hook(lambda *args: calls.append(1))
            for layer in shared.shared_layers
        ]
        actual = shared(batch)
        for handle in handles:
            handle.remove()
        assert len(calls) == len(a.net.layers), "Shared prefix was evaluated more than once"
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
        partial = MultiTaskModel([a, b], merge.average(a, b), 1).eval()
        torch.testing.assert_close(partial(batch), expected, atol=3e-6, rtol=3e-6)
        assert sum(p.numel() for p in shared.parameters()) < sum(
            p.numel() for p in independent.parameters()
        )
        for matrix in shared.group.elements:
            rotated = batch.clone()
            rotated.pos = batch.pos @ matrix.type_as(batch.pos).T
            torch.testing.assert_close(shared(rotated), actual, atol=1e-5, rtol=1e-5)
    with tempfile.TemporaryDirectory(prefix="qm9-multitask-") as directory:
        path = Path(directory) / "bundle.pt"
        save_bundle(shared, path, {"check": True})
        restored = load_bundle(path)
        with torch.inference_mode():
            torch.testing.assert_close(restored(batch), actual, atol=0, rtol=0)
    # Exercise all merge-construction paths on distinct small transformers.
    torch.manual_seed(62)
    b = qm9.QM9Model(other_config).eval()
    b.avg_num_nodes.fill_(5)
    tables = matching_tables(a, b, [batch], "cpu")
    for method in (
        "direct_average",
        "phaseblind_zipit",
        "groupaware_zipit",
        "groupaware_matched_average",
    ):
        aligned, common, metadata = construct(a, b, tables, method, "cpu", batch)
        candidate = MultiTaskModel([a, aligned], common, 1).eval()
        errors = symmetry(candidate, batch, "cpu")
        assert errors["max_absolute_error"] < 1e-4, (method, errors)
    print(
        "PASS: independent specialist reproduction; separate head normalization; partial/full sharing; single prefix evaluation; reduced parameters; strict bundle reload; all four merge paths and all rotations"
    )


def check_graph():
    """Verify literal graph wrapping and exact absorption before using compression."""
    from coordinate_maps import FieldMap, absorb_linear
    from multitask_model import GraphZipitModel, ProjectionDiagnosticModel
    from matching import collect_graph, graph_maps, oracle_graph_maps

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(73)
    group = PLATONIC_GROUPS["octahedron"]
    imap = FieldMap(group, 3, [{0: 3, 4: 9, 5: 11}, {1: 7}, {2: 12, 3: 4}])
    omap = FieldMap(group, 4, [{0: 3, 5: 9, 6: 11}, {1: 7}, {2: 12, 4: 8}, {3: 4, 7: 2}])
    x = torch.randn(9, group.G * 3)
    torch.testing.assert_close(imap.merge(*imap.unmerge(x)), x, atol=2e-6, rtol=2e-6)
    left, right = [PlatonicLinear(group.G * 3, group.G * 4, "octahedron") for _ in range(2)]
    absorbed = absorb_linear(left, right, imap, omap, "octahedron")
    with torch.inference_mode():
        ua, ub = imap.unmerge(x)
        torch.testing.assert_close(
            absorbed(x), omap.merge(left(ua), right(ub)), atol=3e-6, rtol=3e-5
        )
        z = torch.randn(9, group.G * 4)
        copied = omap.unmerge(z)
        wrapped = omap.merge(*(torch.nn.functional.gelu(value) for value in copied))
        torch.testing.assert_close(wrapped, torch.nn.functional.gelu(z), atol=2e-6, rtol=2e-6)
    config = load_config(ROOT / "configs/qm9/smoke.yaml")
    config.model.num_layers = 2
    a = qm9.QM9Model(config).eval()
    config = copy.deepcopy(config)
    config.dataset.target = "mu"
    b = qm9.QM9Model(config).eval()
    a.avg_num_nodes.fill_(5)
    b.avg_num_nodes.fill_(5)
    a.shift.fill_(7)
    a.scale.fill_(3)
    b.shift.fill_(2)
    b.scale.fill_(0.5)
    batch = Batch.from_data_list([fixture()[i] for i in (0, 1)])
    features = collect_graph([a, b], [batch], "cpu")
    components = collect_graph([a, b], [batch], "cpu", input_components=True, preactivations=True)
    for source in components:
        torch.testing.assert_close(
            source["embedding"] + source["position"], source["residual/0"], atol=0, rtol=0
        )
        torch.testing.assert_close(
            a.net.layers[0].activation(source["prehidden/0"]), source["hidden/0"], atol=0, rtol=0
        )
    specs, _ = graph_maps(features, group, "concatenation", "cpu")
    with torch.inference_mode():
        expected = torch.stack([a(batch) * a.scale + a.shift, b(batch) * b.scale + b.shift], -1)
        diagnostic = ProjectionDiagnosticModel([a, b], specs).eval()
        diagnostic.capture_nodes = True
        torch.testing.assert_close(diagnostic(batch), expected, atol=1e-5, rtol=3e-6)
        assert "norm1/0" in diagnostic.captured and "attention/0" in diagnostic.captured
        for embedding, position, total in zip(
            diagnostic.captured["embedding"],
            diagnostic.captured["position"],
            diagnostic.captured["residual/0"],
        ):
            torch.testing.assert_close(embedding + position, total, atol=0, rtol=0)
    for depth in (0, 1, 2):
        model = GraphZipitModel([a, b], specs, depth).eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(batch), expected, atol=1e-5, rtol=3e-6)
    for mode in ("phaseblind", "groupaware"):
        specs, _ = graph_maps(features, group, mode, "cpu")
        model = GraphZipitModel([a, b], specs, 2).eval()
        diagnostic = ProjectionDiagnosticModel([a, b], specs).eval()
        diagnostic.enabled = {
            "residual/0",
            "middle/0",
            "hidden/0",
            "residual/1",
            "middle/1",
            "hidden/1",
            "residual/2",
        }
        with torch.inference_mode():
            torch.testing.assert_close(diagnostic(batch), model(batch), atol=1e-5, rtol=3e-5)
        assert len(diagnostic.statistics) == 2 * len(diagnostic.enabled)
        for node in ("residual/0", "middle/0", "hidden/0", "residual/1", "posthidden/0"):
            diagnostic.enabled = {node}
            assert symmetry(diagnostic, batch, "cpu")["max_absolute_error"] < 1e-4
            assert symmetry(diagnostic, batch, "cpu", atol=1e-4, rtol=1e-5)["within_tolerance"]
        diagnostic.maps["norm1_0"] = copy.deepcopy(diagnostic.maps["residual_0"])
        diagnostic.maps["norm2_0"] = copy.deepcopy(diagnostic.maps["middle_0"])
        for nodes in (
            {"norm1/0"},
            {"norm2/0"},
            {"residual/0", "norm1/0", "middle/0", "norm2/0", "hidden/0", "residual/1"},
        ):
            diagnostic.enabled = nodes
            assert symmetry(diagnostic, batch, "cpu")["max_absolute_error"] < 1e-4
        assert all(layer.identity_skip1 and layer.identity_skip2 for layer in model.shared_layers)
        block = model.shared_layers[0]
        sources = [a.net.layers[0], b.net.layers[0]]
        for i, source in enumerate(sources):
            for key, value in source.interaction.state_dict().items():
                torch.testing.assert_close(
                    block.attentions[i].state_dict()[key], value, atol=0, rtol=0
                )
        hspec = specs["hidden/0"]
        hmap = FieldMap(group, hspec["source_fields"], hspec["clusters"])

        def literal_norm(x, which, input_map, output_map):
            values = [
                getattr(source, which)(
                    value.unflatten(-1, (group.G, input_map.source_fields))
                ).flatten(-2)
                for source, value in zip(sources, input_map.unmerge(x))
            ]
            return output_map.merge(*values)

        with torch.inference_mode():
            z = torch.randn(batch.num_nodes, group.G * block.input_map.output_fields)
            normalized = literal_norm(z, "norm1", block.input_map, block.norm1.output_map)
            inputs = block.norm1.output_map.unmerge(normalized)
            attn = block.middle_map.merge(
                *[
                    source.interaction(
                        value, batch.pos, batch=batch.batch, avg_num_nodes=a.avg_num_nodes
                    )
                    for source, value in zip(sources, inputs)
                ]
            )
            middle = block.middle_map.merge(*block.input_map.unmerge(z)) + attn
            normalized = literal_norm(middle, "norm2", block.middle_map, block.norm2.output_map)
            inputs = block.norm2.output_map.unmerge(normalized)
            pre = hmap.merge(*[source.linear1(value) for source, value in zip(sources, inputs)])
            activated = hmap.merge(
                *[source.activation(value) for source, value in zip(sources, hmap.unmerge(pre))]
            )
            ff = block.output_map.merge(
                *[source.linear2(value) for source, value in zip(sources, hmap.unmerge(activated))]
            )
            literal = block.output_map.merge(*block.middle_map.unmerge(middle)) + ff
            actual = block(z, batch.pos, batch.batch, a.avg_num_nodes)
            torch.testing.assert_close(actual, literal, atol=1e-5, rtol=3e-5)
        errors = symmetry(model, batch, "cpu")
        assert errors["max_absolute_error"] < 1e-4, errors
        with tempfile.TemporaryDirectory(prefix="qm9-graph-") as directory:
            path = Path(directory) / "graph.pt"
            save_bundle(model, path, {"test": mode})
            restored = load_bundle(path)
            with torch.inference_mode():
                torch.testing.assert_close(restored(batch), model(batch), atol=0, rtol=0)
    for transformed_copy in (False, True):
        duplicate = copy.deepcopy(a)
        plans = (
            random_model_coordinates(duplicate, torch.Generator().manual_seed(29))
            if transformed_copy
            else None
        )
        features = collect_graph([a, duplicate], [batch], "cpu")
        automatic, _ = graph_maps(features, group, "groupaware", "cpu")
        oracle = oracle_graph_maps(features, group, plans)
        with torch.inference_mode():
            reference = (a(batch) * a.scale + a.shift)[:, None].expand(-1, 2)
            torch.testing.assert_close(
                duplicate(batch) * duplicate.scale + duplicate.shift,
                reference[:, 0],
                atol=1e-5,
                rtol=3e-5,
            )
            for specs in (automatic, oracle):
                for depth in (1, 2):
                    merged = GraphZipitModel([a, duplicate], specs, depth).eval()
                    torch.testing.assert_close(merged(batch), reference, atol=1e-5, rtol=3e-5)
    print(
        "PASS: identical and exact-gauge self-merges, automatic and known-correspondence maps, partial and full depth"
    )
    print(
        "PASS: noncommutative M/U, MU=I, exact affine absorption, literal whole-block M/f/U equivalence, untouched source attention, lossless concatenation at every depth, tied residual skips, both compression policies, all rotations, graph bundle reload"
    )


def check_orientation():
    """Validate the quotient action, M/U, and training-only pairing selection."""
    from coordinate_maps import OrientationProjection
    from matching import orientation_graph_maps

    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(20261028)
    group = PLATONIC_GROUPS["octahedron"]
    table, width = group.cayley_table, 2
    e = merge.identity_element(group)
    qs = [q for q in range(group.G) if q != e and int(table[q, q]) == e]
    values = [torch.randn(7, group.G * width, generator=rng).double() for _ in range(2)]

    def rotate(x, g):
        return x.unflatten(-1, (group.G, width))[:, table[group.inverse_indices[g]]].flatten(1)

    for phases in ([q] * (2 * width) for q in qs):
        mapping = OrientationProjection(group, width, phases).double()
        compressed = mapping.merge(*values)
        assert compressed.shape[-1] == group.G * width
        torch.testing.assert_close(
            mapping.merge(*mapping.unmerge(compressed)), compressed, atol=0, rtol=0
        )
        projected = mapping.project(*values)
        for g in range(group.G):
            compressed_rotated = compressed.unflatten(-1, (group.G // 2, 2 * width))[
                :, mapping.action[g], mapping.fields
            ].flatten(1)
            torch.testing.assert_close(
                mapping.merge(*(rotate(x, g) for x in values)), compressed_rotated, atol=0, rtol=0
            )
            for actual, expected in zip(
                mapping.unmerge(compressed_rotated), [rotate(x, g) for x in projected]
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Independently check U = pinv(M), rather than relying on project().
        basis = torch.eye(2 * group.G * width, dtype=torch.float64)
        m = mapping.merge(*basis.split(group.G * width, -1)).T
        u = torch.cat(
            mapping.unmerge(torch.eye(mapping.output_channels, dtype=torch.float64)), -1
        ).T
        torch.testing.assert_close(u, torch.linalg.pinv(m), atol=1e-12, rtol=1e-12)
    phases = qs[: 2 * width]
    mixed = OrientationProjection(group, width, phases).double()
    symmetric = mixed.project(*values)
    features = [
        {
            name: x.unflatten(-1, (group.G, width)).float()
            for name in ("residual/0", "middle/0", "residual/1", "hidden/0")
        }
        for x in symmetric
    ]
    for mode in ("shared", "perfield"):
        specs, info = orientation_graph_maps(features, group, mode)
        assert specs["residual/0"] is specs["middle/0"] is specs["residual/1"]
        chosen = OrientationProjection(group, width, specs["residual/0"]["phases"]).double()
        for g in range(group.G):
            for actual, expected in zip(
                chosen.project(*(rotate(x, g) for x in values)),
                [rotate(x, g) for x in chosen.project(*values)],
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if mode == "perfield":
            assert specs["residual/0"]["phases"] == phases
            for actual, expected in zip(chosen.project(*symmetric), symmetric):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        else:
            assert len(set(specs["residual/0"]["phases"])) == 1
            losses = torch.tensor(
                info["selection"]["residual_tied"]["candidate_relative_mse_by_field"]
            )
            assert specs["residual/0"]["phases"][0] == qs[int(losses.mean(1).argmin())]
    try:
        OrientationProjection(group, width, e)
    except ValueError:
        pass
    else:
        raise AssertionError("Identity must not be accepted as a two-element subgroup")
    print(
        "PASS: all order-two q, all 24 rotations, quotient M/U intertwiners, MU=I, U=pinv(M), mixed field pairings, tied training selection and synthetic recovery"
    )


def check_subspace():
    """Validate real Fourier blocks, exact-rank selection, and compression controls."""
    from matching import (
        octahedral_fourier,
        equivariant_pca_maps,
        coset_subspace_maps,
        scalar_zipit_path,
    )
    from coordinate_maps import LinearProjection, projection_checks

    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(20261029)
    group = PLATONIC_GROUPS["octahedron"]
    _, irreps = octahedral_fourier(group)
    for representation in irreps.values():
        for g in range(group.G):
            torch.testing.assert_close(
                representation[g] @ representation,
                representation[group.cayley_table[g]],
                atol=1e-12,
                rtol=1e-12,
            )
    left, right = [torch.randn(80, group.G, 2, generator=rng).double() for _ in range(2)]
    widths = [12, 24, 48, 72, 96]
    maps, diagnostics = equivariant_pca_maps(left, right, group, widths)
    values = torch.cat((left.flatten(1), right.flatten(1)), -1)
    moment = values.T @ values / len(values)
    indices = torch.arange(96).reshape(2, group.G, 2)
    reynolds = torch.zeros_like(moment)
    actions = []
    for g in range(group.G):
        permutation = indices[:, group.cayley_table[group.inverse_indices[g]]].flatten()
        actions.append(permutation)
        reynolds += moment[permutation][:, permutation] / group.G
    for method, by_width in maps.items():
        for rank, spec in by_width.items():
            result = projection_checks(spec["merge"], spec["unmerge"], group)
            assert result["rank"] == rank and result["mu_identity_max_error"] < 1e-12
            assert result["group_commutator_max_error"] < 1e-12, result
            m, u = spec["merge"], spec["unmerge"]
            retained = float(torch.trace(m @ reynolds @ u))
            assert abs(retained - diagnostics[method][rank]["training_retained_energy"]) < 1e-10
            discarded = (values - values @ m.T @ u.T).square().sum() / len(values)
            expected = (
                diagnostics[method][rank]["training_relative_squared_error"]
                * diagnostics[method][rank]["training_total_energy"]
            )
            assert abs(float(discarded) - expected) < 1e-10
            if method == "regular_pca":
                assert (
                    retained
                    <= diagnostics["equivariant_pca"][rank]["training_retained_energy"] + 1e-10
                )
    # Check the compressed action itself, including its group composition law.
    m, u = maps["equivariant_pca"][12].values()
    compressed = torch.stack([m @ u[p] for p in actions])
    for g, permutation in enumerate(actions):
        torch.testing.assert_close(u[permutation], u @ compressed[g], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(
            m[:, permutation.argsort()], compressed[g] @ m, atol=1e-12, rtol=1e-12
        )
        torch.testing.assert_close(
            compressed[g] @ compressed, compressed[group.cayley_table[g]], atol=1e-12, rtol=1e-12
        )
    for data in ((left, right), (torch.zeros_like(left), torch.zeros_like(right))):
        zerosafe, _ = equivariant_pca_maps(*data, group, [12, 48, 96])
        for spec in zerosafe["equivariant_pca"].values():
            assert (
                projection_checks(spec["merge"], spec["unmerge"], group)[
                    "group_commutator_max_error"
                ]
                < 1e-12
            )
    cosets, _ = coset_subspace_maps(left, right, group, [48, 72, 96])
    for rank, spec in cosets.items():
        assert (
            projection_checks(spec["merge"], spec["unmerge"], group)["group_commutator_max_error"]
            < 1e-12
        )
        retained = float(torch.trace(spec["merge"] @ reynolds @ spec["unmerge"]))
        assert retained <= diagnostics["equivariant_pca"][rank]["training_retained_energy"] + 1e-10
    # Two independent invariant signals fit in rank two, despite rank two not
    # being a regular representation of this group.
    signals = torch.randn(80, 2, generator=rng).double()
    invariant = [signals[:, i, None, None].expand(-1, group.G, 1) for i in range(2)]
    flexible, _ = equivariant_pca_maps(*invariant, group, [2, 24, 48])
    spec = flexible["equivariant_pca"][2]
    joint = torch.cat([x.flatten(1) for x in invariant], -1)
    torch.testing.assert_close(
        joint @ spec["merge"].T @ spec["unmerge"].T, joint, atol=1e-12, rtol=1e-12
    )
    scalar, _ = scalar_zipit_path(left, right, [48, 72, 96])
    for rank, spec in scalar.items():
        assert spec["merge"].shape == (rank, 96)
        torch.testing.assert_close(spec["unmerge"].sum(1), torch.ones(96))
    mapping = LinearProjection(**maps["equivariant_pca"][48]).double()
    actual = mapping.project(left.flatten(1), right.flatten(1))
    torch.testing.assert_close(
        torch.cat(actual, -1),
        values @ mapping.merge_matrix.T @ mapping.unmerge_matrix.T,
        atol=0,
        rtol=0,
    )
    print(
        "PASS: real octahedral Fourier basis, all irrep/group laws, exact scalar budgets, both M/U intertwiners, induced representation law, Reynolds energy agreement, PCA optimality controls, degenerate spectra, two-invariant-signal recovery, coset budgets, unchanged official scalar path"
    )


def check_subspace_block():
    """Check projection placement around GELU and joint first-block execution."""
    from coordinate_maps import LinearProjection, projection_checks
    from matching import equivariant_pca_maps
    from multitask_model import ProjectionDiagnosticModel

    torch.set_num_threads(2)
    torch.manual_seed(20261030)
    config = load_config(ROOT / "configs/qm9/smoke.yaml")
    config.model.num_layers = 2
    a = qm9.QM9Model(config).eval()
    config = copy.deepcopy(config)
    config.dataset.target = "mu"
    b = qm9.QM9Model(config).eval()
    a.avg_num_nodes.fill_(5)
    b.avg_num_nodes.fill_(5)
    batch = Batch.from_data_list([fixture()[i] for i in (0, 1)])
    features = merge.collect_graph([a, b], [batch], "cpu", preactivations=True)
    specs, _ = merge.graph_maps(features, a.net.group, "concatenation", "cpu")
    model = ProjectionDiagnosticModel([a, b], specs).eval()
    model.capture_nodes = True
    with torch.inference_mode():
        reference = model(batch)
    original = {name: [v.clone() for v in values] for name, values in model.captured.items()}
    expected_nodes = {
        "residual/0": "residual/0",
        "middle/0": "middle/0",
        "hidden/0": "prehidden/0",
        "posthidden/0": "hidden/0",
        "residual/1": "residual/1",
    }
    fitted = {}
    for node, feature in expected_nodes.items():
        channels = features[0][feature].shape[1] * features[0][feature].shape[2]
        identity = torch.eye(2 * channels)
        model.maps[node.replace("/", "_")] = LinearProjection(identity, identity)
        maps, _ = equivariant_pca_maps(
            features[0][feature],
            features[1][feature],
            a.net.group,
            [channels],
            regular_control=False,
        )
        assert not maps["regular_pca"]
        fitted[node] = maps["equivariant_pca"][channels]
        checks = projection_checks(**fitted[node], group=a.net.group)
        assert checks["group_commutator_max_error"] < 1e-12
    model.enabled = set(expected_nodes)
    with torch.inference_mode():
        torch.testing.assert_close(model(batch), reference, atol=1e-6, rtol=1e-6)
    # Explicitly distinguish mean(GELU(a), GELU(b)) from GELU(mean(a,b)).
    channels = original["hidden/0"][0].shape[-1]
    basis = torch.cat((torch.eye(channels), torch.eye(channels)), 0) / np.sqrt(2)
    average = LinearProjection(basis.T, basis)
    model.maps["hidden_0"] = average
    model.enabled = {"hidden/0"}
    with torch.inference_mode():
        model(batch)
    pre_mean = sum(original["hidden/0"]) / 2
    for value in model.captured["posthidden/0"]:
        torch.testing.assert_close(
            value, a.net.layers[0].activation(pre_mean), atol=1e-6, rtol=1e-6
        )
    # A distinct explicit posthidden map must take precedence over hidden_0.
    full_identity = torch.eye(2 * channels)
    model.maps["posthidden_0"] = LinearProjection(full_identity, full_identity)
    model.enabled = {"posthidden/0"}
    with torch.inference_mode():
        model(batch)
    for value, expected in zip(model.captured["posthidden/0"], original["posthidden/0"]):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
    model.maps["posthidden_0"] = copy.deepcopy(average)
    with torch.inference_mode():
        model(batch)
    post_mean = sum(original["posthidden/0"]) / 2
    for value, expected in zip(model.captured["hidden/0"], original["hidden/0"]):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
    for value in model.captured["posthidden/0"]:
        torch.testing.assert_close(value, post_mean, atol=1e-6, rtol=1e-6)
    assert float((post_mean - a.net.layers[0].activation(pre_mean)).abs().max()) > 1e-6
    # Historical posthidden -> hidden fallback remains valid without an explicit map.
    del model.maps["posthidden_0"]
    with torch.inference_mode():
        model(batch)
    for value in model.captured["posthidden/0"]:
        torch.testing.assert_close(value, post_mean, atol=1e-6, rtol=1e-6)
    for node, spec in fitted.items():
        model.maps[node.replace("/", "_")] = LinearProjection(**spec)
    for hidden_node in ("hidden/0", "posthidden/0"):
        model.enabled = {"residual/0", "middle/0", hidden_node, "residual/1"}
        model.statistics = {}
        with torch.inference_mode():
            assert torch.isfinite(model(batch)).all()
        assert set(model.statistics) == {
            f"{node}/source{i}" for node in model.enabled for i in (0, 1)
        }
        assert symmetry(model, batch, "cpu", atol=2e-4, rtol=2e-5)["within_tolerance"]
    print(
        "PASS: exact pre/post-GELU placement, distinct maps and legacy fallback, full-rank joint source recovery, PCA at all five interfaces, joint pre/post profiles and all 24 rotations"
    )


def check_shared_ffn():
    """Validate a real one-FFN model, compact maps, fitting and standalone reload."""
    from shared_ffn import (
        SharedFFNModel,
        IrrepProjection,
        initialize_hidden,
        training_examples,
        fit_output,
        distill,
        resources,
    )
    from coordinate_maps import LinearProjection
    from multitask_model import ProjectionDiagnosticModel

    torch.set_num_threads(2)
    torch.manual_seed(20261031)
    config = load_config(ROOT / "configs/qm9/smoke.yaml")
    config.model.num_layers = 2
    a = qm9.QM9Model(config).eval()
    config = copy.deepcopy(config)
    config.dataset.target = "mu"
    b = qm9.QM9Model(config).eval()
    for model in (a, b):
        model.avg_num_nodes.fill_(5)
    sources = [a, b]
    batch = Batch.from_data_list([fixture()[i] for i in (0, 1)])
    features = merge.collect_graph(sources, [batch], "cpu", preactivations=True)
    width = a.net.hidden_dim
    maps, info = merge.equivariant_pca_maps(
        features[0]["residual/1"],
        features[1]["residual/1"],
        a.net.group,
        [width],
        regular_control=False,
    )
    spec = maps["equivariant_pca"][width]
    copies = info["equivariant_pca"][width]["copies_by_irrep"]
    teacher = ProjectionDiagnosticModel(sources, {}).eval()
    teacher.maps["residual_1"] = LinearProjection(**spec)
    teacher.enabled = {"residual/1"}
    compact = IrrepProjection(a.net.group, width // a.net.group.G, copies, spec["merge"])
    values = [f["residual/1"].flatten(1) for f in features]
    dense = LinearProjection(**spec)
    torch.testing.assert_close(compact.merge(*values), dense.merge(*values), atol=3e-6, rtol=3e-6)
    for actual, expected in zip(compact.project(*values), dense.project(*values)):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    # Check the physical model's two-source layout and induced output action.
    output = compact.merge(*values)
    for g in range(a.net.group.G):
        indices = a.net.group.cayley_table[a.net.group.inverse_indices[g]]
        rotated = [x.unflatten(-1, (a.net.group.G, -1))[:, indices].flatten(1) for x in values]
        q = spec["unmerge"]
        permutation = torch.arange(2 * width).reshape(2, a.net.group.G, -1)[:, indices].flatten()
        action = spec["merge"] @ q[permutation]
        torch.testing.assert_close(
            compact.merge(*rotated), output @ action.float().T, atol=3e-6, rtol=3e-6
        )
    student = SharedFFNModel(
        sources, copies, a.net.layers[0].linear1.out_channels, spec["merge"]
    ).eval()
    initialize_hidden(student, sources, features)
    assert resources(student)["parameters"] < resources(teacher)["parameters"]
    assert all(
        not hasattr(layers[0], name)
        for layers in student.tails
        for name in ("linear1", "linear2", "activation")
    )
    assert all(
        name.startswith("shared_ffn.") for name, p in student.named_parameters() if p.requires_grad
    )
    inputs, target = training_examples(sources, features, student.maps["residual_1"], "cpu")
    fit_output(student.shared_ffn, inputs, target)
    with torch.inference_mode():
        assert torch.isfinite(student(batch)).all()
    history = distill(student.shared_ffn, (inputs, target), (inputs, target), steps=2, batch_size=4)
    assert history["holdout_relative_mse"] >= 0
    assert symmetry(student, batch, "cpu", atol=3e-4, rtol=3e-5)["within_tolerance"]
    with tempfile.TemporaryDirectory(prefix="qm9-shared-ffn-") as directory:
        path = Path(directory) / "candidate.pt"
        save_bundle(student, path, {"synthetic": True})
        restored = load_bundle(path)
        with torch.inference_mode():
            torch.testing.assert_close(restored(batch), student(batch), atol=1e-6, rtol=1e-6)
        assert all(not hasattr(layers[0], "linear1") for layers in restored.tails)
    print(
        "PASS: compact PCA map/decoder versus dense M/U, all induced group actions, regular hidden initialization, source FFNs removed, one trainable FFN, constrained ridge and gradients, equivariance, strict standalone reload"
    )


def run(scope="all"):
    checks = {
        "training": check_training,
        "coordinates": check_coordinates,
        "merging": check_merging,
        "multitask": check_multitask,
        "graph": check_graph,
        "orientation": check_orientation,
        "subspace": check_subspace,
        "subspace-block": check_subspace_block,
        "shared-ffn": check_shared_ffn,
    }
    for name in checks if scope == "all" else [scope]:
        checks[name]()
