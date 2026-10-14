"""Checks for symmetry, matching, gradients, splits and checkpoint I/O."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from common.engine import evaluate
from common.runtime import save_checkpoint, seed_everything, select_device
from escnn import gspaces, nn as enn

from experiments.mnist.data import (augment_c4, augment_d4, stratified_indices,
                                    training_data, transform_d4)
from experiments.mnist.disjoint_tasks import _field_map, build_task_model
from experiments.mnist.models import build_model, count_parameters
from experiments.mnist.finite_group import cyclic_group, dihedral_group
from experiments.mnist.alignment import apply_permutations, layer_specs
from experiments.mnist.run import (interpolate_state_dict, rotation_actions,
                                   state_max_abs_difference, verify_aligned_endpoint,
                                   independent_seed_pairs, symmetry_actions)
from experiments.mnist.zipit import (ZipMap, collect_correlations, match_zipit,
                                     merge_state_dicts)
from experiments.mnist.zipit_eq import (expand_equivariant_model,
                                        collect_regular_correlations,
                                        match_phase_zipit,
                                        match_regular_zipit,
                                        merge_expanded_models,
                                        pooled_unmerge_from_channels,
                                        project_expanded_model_to_equivariant,
                                        project_regular_conv_weight)


class MnistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameter_matching_and_output(self):
        for group in ("C4", "D4"):
            for family in ("eq", "cnn"):
                with self.subTest(group=group, family=family):
                    seed_everything(0)
                    model, metadata = build_model(family, 0.125, group)
                    self.assertEqual(metadata["group"], group)
                    self.assertEqual(metadata["group_order"], 4 if group == "C4" else 8)
                    self.assertLess(metadata["parameter_mismatch_fraction"], 0.02)
                    self.assertEqual(count_parameters(model), metadata[f"{family}_parameters"])
                    self.assertEqual(model(torch.randn(4, 1, 29, 29)).shape, (4, 10))

    def test_d4_image_actions_match_escnn_element_order(self):
        space = gspaces.flipRot2dOnR2(N=4)
        field_type = enn.FieldType(space, [space.trivial_repr])
        images = torch.arange(2 * 29**2).reshape(2, 1, 29, 29).float()
        geometric = enn.GeometricTensor(images, field_type)
        group = dihedral_group(4)
        self.assertEqual(len(space.fibergroup.elements), 8)
        for element, escnn_element in enumerate(space.fibergroup.elements):
            with self.subTest(element=element):
                expected = geometric.transform(escnn_element).tensor
                torch.testing.assert_close(transform_d4(images, element), expected)
                torch.testing.assert_close(
                    group.left_regular_matrix(element),
                    torch.as_tensor(
                        space.regular_repr(escnn_element), dtype=torch.float32),
                )

    def test_d4_eq_invariance_survives_update_and_tensor_expansion(self):
        seed_everything(0)
        model, _ = build_model("eq", 0.125, "D4")
        images = torch.randn(2, 1, 29, 29)
        actions = symmetry_actions("D4")
        for update in range(2):
            model.eval()
            with torch.no_grad():
                expected = model(images)
                for label, action in actions[1:]:
                    with self.subTest(update=update, action=label):
                        torch.testing.assert_close(
                            model(action(images)), expected, atol=3e-5, rtol=3e-4)
                expanded = expand_equivariant_model(model, True).eval()
                torch.testing.assert_close(expanded(images), expected)
            if update == 0:
                model.train()
                optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(images), torch.arange(2)).backward()
                self.assertTrue(all(torch.isfinite(parameter.grad).all()
                                    for parameter in model.parameters()
                                    if parameter.requires_grad and parameter.grad is not None))
                optimizer.step()

    def test_eq_invariance_before_and_after_update(self):
        seed_everything(0)
        model, _ = build_model("eq", 0.125)
        images = torch.randn(4, 1, 29, 29)
        for _ in range(2):
            model.eval()
            with torch.no_grad():
                expected = model(images)
                for turn in range(1, 4):
                    torch.testing.assert_close(model(torch.rot90(images, turn, (-2, -1))),
                                               expected, atol=2e-5, rtol=2e-4)
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(images), torch.arange(4)).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                if p.requires_grad and p.grad is not None))
            optimizer.step()

    def test_unrestricted_cnn_is_not_forced_invariant(self):
        seed_everything(0)
        model, _ = build_model("cnn", 0.125)
        model.train()
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            error = (model(images) - model(torch.rot90(images, 1, (-2, -1)))).abs().max().item()
        self.assertGreater(error, 1e-4)

    def test_bidirectional_state_interpolation_is_symmetric(self):
        left = {"weight": torch.randn(3, 4), "count": torch.tensor(7)}
        right = {"weight": torch.randn(3, 4), "count": torch.tensor(7)}
        for alpha in torch.linspace(0, 1, 11).tolist():
            forward = interpolate_state_dict(left, right, alpha)
            reverse = interpolate_state_dict(right, left, 1.0 - alpha)
            self.assertLessEqual(
                state_max_abs_difference(forward, reverse),
                3 * torch.finfo(torch.float32).eps,
            )
        with self.assertRaises(ValueError):
            interpolate_state_dict(left, {**right, "count": torch.tensor(8)}, 0.5)

    def test_independent_seed_pairing(self):
        seeds = list(range(10))
        self.assertEqual(len(independent_seed_pairs(seeds, "all")), 45)
        self.assertEqual(
            independent_seed_pairs(seeds, "disjoint"),
            [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
        )
        with self.assertRaises(ValueError):
            independent_seed_pairs([0, 1, 2], "disjoint")

    def test_hidden_permutations_preserve_predictions(self):
        images = torch.randn(4, 1, 29, 29)
        for family in ("cnn", "eq"):
            model, _ = build_model(family, 0.125)
            specs, final_weight = layer_specs(model, family)
            permutations = [torch.arange(spec.units - 1, -1, -1) for spec in specs]
            state = model.state_dict()
            permuted = apply_permutations(state, specs, final_weight, permutations)
            model.eval()
            with torch.no_grad():
                expected = model(images)
            other, _ = build_model(family, 0.125)
            other.load_state_dict(permuted, strict=True)
            other.eval()
            with torch.no_grad():
                actual = other(images)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)

    def test_zipit_matches_correlated_features_across_models(self):
        correlation = torch.eye(4)
        correlation[0, 3] = correlation[3, 0] = 0.9
        correlation[1, 2] = correlation[2, 1] = 0.8

        result = match_zipit(correlation, alpha=0.0, beta=0.0)

        clusters = {frozenset(torch.where(result.unmerge[:, column] > 0)[0].tolist())
                    for column in range(2)}
        self.assertEqual(clusters, {frozenset((0, 3)), frozenset((1, 2))})
        torch.testing.assert_close(result.merge @ result.unmerge, torch.eye(2))
        self.assertEqual(result.metadata["within_model_merges"], [0, 0])

    def test_zipit_collects_layer_correlations_for_both_families(self):
        loader = DataLoader(
            TensorDataset(torch.randn(2, 1, 29, 29), torch.zeros(2, dtype=torch.long)),
            batch_size=2,
        )
        for family in ("cnn", "eq"):
            with self.subTest(family=family):
                models = [build_model(family, 0.125)[0].eval() for _ in range(2)]
                specs, _ = layer_specs(models[0], family)

                correlations, seen = collect_correlations(
                    models, family, [spec.units for spec in specs], loader,
                    torch.device("cpu"), max_examples=2, samples_per_batch=32,
                    rotations=False,
                )

                self.assertEqual(seen, 2)
                self.assertEqual(len(correlations), len(specs))
                for correlation, spec in zip(correlations, specs):
                    self.assertEqual(correlation.shape, (2 * spec.units, 2 * spec.units))
                    self.assertTrue(torch.isfinite(correlation).all())
                    torch.testing.assert_close(correlation, correlation.T)

    def test_identity_zip_preserves_both_model_families(self):
        for family in ("cnn", "eq"):
            with self.subTest(family=family):
                model, _ = build_model(family, 0.125)
                specs, _ = layer_specs(model, family)
                maps = []
                for spec in specs:
                    identity = torch.eye(spec.units)
                    maps.append(ZipMap(
                        merge=torch.cat((0.5 * identity, 0.5 * identity), dim=1),
                        unmerge=torch.cat((identity, identity), dim=0),
                        metadata={},
                    ))
                state = model.state_dict()

                merged = merge_state_dicts(state, state, model, family, maps)

                self.assertEqual(merged.keys(), state.keys())
                for key in state:
                    torch.testing.assert_close(merged[key], state[key])
                other, _ = build_model(family, 0.125)
                other.load_state_dict(merged, strict=True)

    def test_field_zip_preserves_eq_invariance(self):
        seed_everything(0)
        left, _ = build_model("eq", 0.125)
        seed_everything(1)
        right, _ = build_model("eq", 0.125)
        specs, _ = layer_specs(left, "eq")
        maps = []
        generator = torch.Generator().manual_seed(2)
        for spec in specs:
            correlation = torch.rand(2 * spec.units, 2 * spec.units,
                                     generator=generator)
            correlation = 0.5 * (correlation + correlation.T)
            correlation.fill_diagonal_(1.0)
            maps.append(match_zipit(correlation))
        merged = merge_state_dicts(left.state_dict(), right.state_dict(),
                                   left, "eq", maps)
        model, _ = build_model("eq", 0.125)
        model.load_state_dict(merged, strict=True)
        model.eval()
        images = torch.randn(4, 1, 29, 29)

        with torch.no_grad():
            expected = model(images)
            for turn in range(1, 4):
                torch.testing.assert_close(
                    model(torch.rot90(images, turn, (-2, -1))), expected,
                    atol=2e-5, rtol=2e-4,
                )

    def test_expanded_eq_controls_reproduce_endpoint(self):
        model, _ = build_model("eq", 0.125)
        model.eval()
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            expected = model(images)
            for tied in (True, False):
                expanded = expand_equivariant_model(model, tied).eval()
                torch.testing.assert_close(expanded(images), expected)

    def test_disjoint_task_expansion_and_field_map(self):
        endpoint, _ = build_task_model("eq", 0.125)
        expanded = expand_equivariant_model(endpoint.eval(), True)
        self.assertEqual(expanded.fully_net[3].out_features, 5)
        base = match_zipit(torch.eye(6))
        # ``match_zipit().merge`` is a transposed, non-contiguous view.
        self.assertFalse(base.merge.is_contiguous())
        regular = _field_map(base, 4)
        self.assertEqual(regular.channel_merge.shape, (12, 24))
        self.assertEqual(regular.channel_unmerge.shape, (24, 12))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device regression")
    def test_zipit_state_merge_moves_maps_to_checkpoint_device(self):
        model, _ = build_task_model("cnn", 0.125)
        model = model.cuda()
        specs, _ = layer_specs(model, "cnn")
        maps = []
        for spec in specs:
            identity = torch.eye(spec.units)
            maps.append(ZipMap(
                torch.cat((0.5 * identity, 0.5 * identity), dim=1),
                torch.cat((identity, identity), dim=0), {},
            ))
        merged = merge_state_dicts(
            model.state_dict(), model.state_dict(), model, "cnn", maps)
        self.assertTrue(all(not value.is_floating_point() or value.is_cuda
                            for value in merged.values()))

    def test_phase_zip_preserves_invariance_but_basic_channels_need_not(self):
        seed_everything(0)
        original = [build_model("eq", 0.125)[0].eval() for _ in range(2)]
        tied = [expand_equivariant_model(model, True) for model in original]
        basic = [expand_equivariant_model(model, False) for model in original]
        generator = torch.Generator().manual_seed(4)
        phase_maps, basic_maps = [], []
        for fields in tied[0].fields:
            phase_maps.append(match_phase_zipit(
                torch.rand(4, 2 * fields, 2 * fields, generator=generator)))
            channels = 4 * fields
            correlation = torch.rand(2 * channels, 2 * channels, generator=generator)
            correlation = 0.5 * (correlation + correlation.T)
            correlation.fill_diagonal_(1.0)
            basic_maps.append(match_zipit(correlation))
        hidden = torch.rand(128, 128, generator=generator)
        hidden = 0.5 * (hidden + hidden.T)
        hidden.fill_diagonal_(1.0)
        hidden_map = match_zipit(hidden)
        phase_model = merge_expanded_models(
            tied[0], tied[1], phase_maps, hidden_map, True).eval()
        basic_model = merge_expanded_models(
            basic[0], basic[1], basic_maps, hidden_map, False).eval()
        for zip_map in phase_maps:
            torch.testing.assert_close(
                zip_map.channel_merge @ zip_map.channel_unmerge,
                torch.eye(zip_map.channel_merge.shape[0]),
            )
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            phase_error = (phase_model(images) - phase_model(
                torch.rot90(images, 1, (-2, -1)))).abs().max().item()
            basic_error = (basic_model(images) - basic_model(
                torch.rot90(images, 1, (-2, -1)))).abs().max().item()
        self.assertLess(phase_error, 2e-5)
        self.assertGreater(basic_error, 1e-4)

    def test_regular_zip_maps_intertwine_c4_and_d4(self):
        generator = torch.Generator().manual_seed(9)
        for group in (cyclic_group(4), dihedral_group(4)):
            with self.subTest(group=group.name):
                fields = 5
                correlations = torch.rand(
                    group.order, 2 * fields, 2 * fields, generator=generator)
                zip_map = match_regular_zipit(correlations, group)
                source_identity = torch.eye(2 * fields)
                merged_identity = torch.eye(fields)
                for element in range(group.order):
                    regular = group.left_regular_matrix(element)
                    source_action = torch.kron(source_identity, regular)
                    merged_action = torch.kron(merged_identity, regular)
                    torch.testing.assert_close(
                        zip_map.channel_merge @ source_action,
                        merged_action @ zip_map.channel_merge,
                    )
                    torch.testing.assert_close(
                        zip_map.channel_unmerge @ merged_action,
                        source_action @ zip_map.channel_unmerge,
                    )
        d4 = dihedral_group(4)
        self.assertNotEqual(d4.multiply(1, 4), d4.multiply(4, 1))

    def test_d4_group_aware_zip_preserves_invariance(self):
        group = dihedral_group(4)
        original = [build_model("eq", 0.125, "D4")[0].eval() for _ in range(2)]
        expanded = [expand_equivariant_model(model, True) for model in original]
        generator = torch.Generator().manual_seed(14)
        maps = [match_regular_zipit(
            torch.rand(group.order, 2 * fields, 2 * fields, generator=generator),
            group,
        ) for fields in expanded[0].fields]
        hidden = torch.rand(128, 128, generator=generator)
        hidden = 0.5 * (hidden + hidden.T)
        hidden.fill_diagonal_(1.0)
        merged = merge_expanded_models(
            expanded[0], expanded[1], maps, match_zipit(hidden), True).eval()
        images = torch.randn(2, 1, 29, 29)
        with torch.no_grad():
            expected = merged(images)
            for label, action in symmetry_actions("D4")[1:]:
                with self.subTest(action=label):
                    torch.testing.assert_close(
                        merged(action(images)), expected, atol=3e-5, rtol=3e-4)

        fields = expanded[0].fields[-1]
        identity = torch.eye(group.order * fields)
        pooled = pooled_unmerge_from_channels(
            torch.cat((identity, identity)), fields, group.order)
        torch.testing.assert_close(
            pooled, torch.cat((torch.eye(fields), torch.eye(fields))))

    def test_regular_kernel_projection_is_exact_and_idempotent(self):
        for group_name, group in (("C4", cyclic_group(4)),
                                  ("D4", dihedral_group(4))):
            with self.subTest(group=group_name):
                model = build_model("eq", 0.125, group_name)[0].eval()
                expanded = expand_equivariant_model(model, True).eval()
                for index, convolution in enumerate(expanded.convs):
                    projected = project_regular_conv_weight(
                        convolution.weight, group, expanded.fields[index],
                        None if index == 0 else expanded.fields[index - 1],
                    )
                    torch.testing.assert_close(
                        projected, convolution.weight, atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(
                        project_regular_conv_weight(
                            projected, group, expanded.fields[index],
                            None if index == 0 else expanded.fields[index - 1],
                        ),
                        projected, atol=2e-6, rtol=2e-5,
                    )

    def test_projected_unconstrained_model_recovers_invariance(self):
        generator = torch.Generator().manual_seed(37)
        for group_name, group in (("C4", cyclic_group(4)),
                                  ("D4", dihedral_group(4))):
            with self.subTest(group=group_name):
                endpoint = build_model("eq", 0.125, group_name)[0].eval()
                unconstrained = expand_equivariant_model(endpoint, False).eval()
                with torch.no_grad():
                    for convolution in unconstrained.convs:
                        convolution.weight.add_(
                            0.02 * torch.randn(
                                convolution.weight.shape, generator=generator))
                projected, diagnostics = project_expanded_model_to_equivariant(
                    unconstrained, group)
                projected.eval()
                self.assertTrue(projected.tied_batch_norm)
                self.assertGreater(
                    diagnostics["convolution_relative_frobenius_change_mean"], 0)
                images = torch.randn(2, 1, 29, 29, generator=generator)
                with torch.no_grad():
                    expected = projected(images)
                    for label, action in symmetry_actions(group_name)[1:]:
                        with self.subTest(group=group_name, action=label):
                            torch.testing.assert_close(
                                projected(action(images)), expected,
                                atol=4e-5, rtol=4e-4)

    def test_d4_regular_correlation_collection(self):
        group = dihedral_group(4)
        models = [expand_equivariant_model(
            build_model("eq", 0.125, "D4")[0].eval(), True).eval()
                  for _ in range(2)]
        loader = DataLoader(TensorDataset(
            torch.randn(2, 1, 29, 29), torch.zeros(2, dtype=torch.long)),
            batch_size=2)
        correlations, hidden, seen = collect_regular_correlations(
            models, loader, torch.device("cpu"), 2, group,
            [action for _, action in symmetry_actions("D4")],
            samples_per_batch=16,
        )
        self.assertEqual(seen, 2)
        self.assertEqual(len(correlations), 6)
        for value, fields in zip(correlations, models[0].fields):
            self.assertEqual(value.shape, (group.order, 2 * fields, 2 * fields))
            self.assertTrue(torch.isfinite(value).all())
        self.assertEqual(hidden.shape, (128, 128))
        self.assertTrue(torch.isfinite(hidden).all())

    def test_eval_checkpoint_roundtrip_and_training_mode(self):
        for family in ("eq", "cnn"):
            model, _ = build_model(family, 0.125)
            images = torch.randn(4, 1, 29, 29)
            model(images)
            model.eval()
            with torch.no_grad():
                expected = model(images)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                save_checkpoint(path, model, {"family": family})
                self.assertFalse(model.training)
                other, _ = build_model(family, 0.125)
                other.load_state_dict(torch.load(path, weights_only=True)["state_dict"], strict=True)
                other.eval()
                with torch.no_grad():
                    torch.testing.assert_close(other(images), expected)

    def test_aligned_endpoint_verification_loads_eq_training_checkpoint(self):
        model, _ = build_model("eq", 0.125)
        state = model.state_dict()
        loader = DataLoader(
            TensorDataset(torch.randn(2, 1, 29, 29), torch.zeros(2, dtype=torch.long)),
            batch_size=2,
        )

        result = verify_aligned_endpoint(
            state, state, lambda: build_model("eq", 0.125)[0], loader,
            torch.device("cpu"),
        )

        self.assertEqual(result["max_logit_abs_difference"], 0.0)
        self.assertEqual(result["max_probability_abs_difference"], 0.0)

        changed = {key: value.clone() for key, value in state.items()}
        changed["fully_net.3.bias"][0] += 0.1
        with self.assertRaisesRegex(RuntimeError, "Alignment changed endpoint predictions"):
            verify_aligned_endpoint(
                state, changed, lambda: build_model("eq", 0.125)[0], loader,
                torch.device("cpu"),
            )

    def test_metrics_count_all_rotations_and_restore_mode(self):
        model, _ = build_model("eq", 0.125)
        dataset = TensorDataset(torch.randn(10, 1, 29, 29), torch.arange(10))
        result = evaluate(model, DataLoader(dataset, batch_size=5), torch.device("cpu"), rotation_actions())
        self.assertTrue(model.training)
        self.assertEqual(sum(result["class_support"]), 40)
        self.assertEqual(result["class_support"], [4] * 10)
        self.assertEqual(sum(result["predicted_class_counts"]), 40)
        self.assertLess(result["invariance_error"], 1e-10)

    def test_stratified_selection_and_exact_augmentation(self):
        labels = torch.arange(10).repeat(20)
        indices = stratified_indices(labels, 51, 1)
        torch.testing.assert_close(indices, stratified_indices(labels, 51, 1))
        self.assertEqual(len(indices.unique()), 51)
        self.assertEqual(torch.bincount(labels[indices]).tolist(), [6] + [5] * 9)
        images = torch.arange(4 * 29**2).reshape(4, 1, 29, 29).float()
        result = augment_c4(images, torch.Generator().manual_seed(3))
        for original, rotated in zip(images, result):
            self.assertTrue(any(torch.equal(torch.rot90(original, k, (-2, -1)), rotated) for k in range(4)))
        reflected = augment_d4(images, torch.Generator().manual_seed(4))
        for original, transformed in zip(images, reflected):
            self.assertTrue(any(torch.equal(transform_d4(original, element), transformed)
                                for element in range(8)))

    def test_available_devices_forward_backward(self):
        for name in ("cpu", "cuda", "mps"):
            try:
                device = select_device(name)
            except ValueError:
                continue
            for family in ("eq", "cnn"):
                with self.subTest(device=name, family=family):
                    model, _ = build_model(family, 0.125)
                    model.to(device)
                    x = torch.randn(4, 1, 29, 29, device=device)
                    torch.nn.functional.cross_entropy(model(x), torch.arange(4, device=device)).backward()
                    self.assertTrue(any(p.grad is not None for p in model.parameters() if p.requires_grad))

    def test_train_validation_are_disjoint_and_repeatable(self):
        dataset = TensorDataset(torch.zeros(200, 1, 29, 29), torch.arange(10).repeat(20))
        dataset.targets = dataset.tensors[1]
        config = dict(validation_size=20, split_seed=5, train_limit=30, validation_limit=10)
        with patch("experiments.mnist.data.MNIST", return_value=dataset) as source:
            _, _, first = training_data("unused", config)
            _, _, second = training_data("unused", config)
        self.assertEqual(first, second)
        self.assertFalse(set(first["train"]) & set(first["validation"]))
        self.assertEqual(len(first["train"]), 30)
        self.assertEqual(len(first["validation"]), 10)
        self.assertTrue(all(call.kwargs["train"] for call in source.call_args_list))


if __name__ == "__main__":
    unittest.main()
