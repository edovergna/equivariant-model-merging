"""Checks for symmetry, matching, gradients, splits and checkpoint I/O."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from common.engine import evaluate
from common.runtime import save_checkpoint, seed_everything, select_device
from experiments.mnist.data import augment_c4, stratified_indices, training_data
from experiments.mnist.models import build_model, count_parameters
from experiments.mnist.alignment import apply_permutations, layer_specs
from experiments.mnist.run import (interpolate_state_dict, rotation_actions,
                                   state_max_abs_difference)


class MnistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameter_matching_and_output(self):
        for family in ("eq", "cnn"):
            seed_everything(0)
            model, metadata = build_model(family, 0.125)
            self.assertLess(metadata["parameter_mismatch_fraction"], 0.02)
            self.assertEqual(count_parameters(model), metadata[f"{family}_parameters"])
            self.assertEqual(model(torch.randn(4, 1, 29, 29)).shape, (4, 10))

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
            self.assertLessEqual(state_max_abs_difference(forward, reverse), 2e-7)
        with self.assertRaises(ValueError):
            interpolate_state_dict(left, {**right, "count": torch.tensor(8)}, 0.5)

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
