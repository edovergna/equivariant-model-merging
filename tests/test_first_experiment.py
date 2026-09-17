import unittest
from itertools import permutations

import torch
from torch.utils.data import DataLoader, TensorDataset

from interpolate import (
    _minimum_cost_assignment,
    OutputEnsemble,
    align_hidden_units,
    build_pair_statistics,
    interpolate_state_dict,
    summarize_barriers,
)
from main import build_model, make_loaders
from train import fit
from utils import count_parameters


class FirstExperimentTests(unittest.TestCase):
    def test_models_match_parameter_budget_and_shape(self):
        x = torch.randn(4, 1, 8)
        for architecture in ("equivariant", "non_equivariant"):
            with self.subTest(architecture=architecture):
                model = build_model(architecture)
                self.assertEqual(count_parameters(model), 128)
                self.assertEqual(model(x).shape, x.shape)

    def test_model_width_controls_matching_parameter_counts(self):
        for hidden_dim in (1, 4, 16):
            counts = {
                count_parameters(build_model(architecture, hidden_dim))
                for architecture in ("equivariant", "non_equivariant")
            }
            self.assertEqual(counts, {16 * hidden_dim})

    def test_polynomial_assignment_matches_brute_force(self):
        generator = torch.Generator().manual_seed(7)
        costs = torch.rand(5, 5, generator=generator)
        assignment = _minimum_cost_assignment(costs)
        found_cost = sum(float(costs[row, col]) for row, col in enumerate(assignment))
        expected_cost = min(
            sum(float(costs[row, col]) for row, col in enumerate(candidate))
            for candidate in permutations(range(5))
        )
        self.assertAlmostEqual(found_cost, expected_cost, places=6)

    def test_data_splits_are_shared_across_training_seeds(self):
        loaders_a = make_loaders(data_seed=42, batch_size=32, train_seed=0)
        loaders_b = make_loaders(data_seed=42, batch_size=32, train_seed=4)

        for split_a, split_b in zip(loaders_a, loaders_b):
            dataset_a = split_a.dataset
            dataset_b = split_b.dataset
            self.assertEqual(dataset_a.indices, dataset_b.indices)
            torch.testing.assert_close(dataset_a.dataset.tensors[0], dataset_b.dataset.tensors[0])
            torch.testing.assert_close(dataset_a.dataset.tensors[1], dataset_b.dataset.tensors[1])

    def test_interpolation_endpoints_equal_input_states(self):
        model_a = build_model("non_equivariant")
        model_b = build_model("non_equivariant")
        state_a = model_a.state_dict()
        state_b = model_b.state_dict()

        at_zero = interpolate_state_dict(state_a, state_b, 0.0)
        at_one = interpolate_state_dict(state_a, state_b, 1.0)
        for name in state_a:
            torch.testing.assert_close(at_zero[name], state_a[name])
            torch.testing.assert_close(at_one[name], state_b[name])

    def test_alignment_preserves_candidate_function(self):
        x = torch.randn(5, 1, 8)
        for architecture in ("equivariant", "non_equivariant"):
            with self.subTest(architecture=architecture):
                reference = build_model(architecture)
                candidate = build_model(architecture)
                expected = candidate(x)
                aligned_state = align_hidden_units(
                    reference.state_dict(),
                    candidate.state_dict(),
                    architecture,
                )
                aligned_candidate = build_model(architecture)
                aligned_candidate.load_state_dict(aligned_state)
                torch.testing.assert_close(aligned_candidate(x), expected)

    def test_phase_alignment_recovers_shifted_convolution_channels(self):
        reference = build_model("equivariant", hidden_dim=4)
        reference_state = reference.state_dict()
        shifted_state = {name: value.clone() for name, value in reference_state.items()}
        for channel, (phase, sign) in enumerate(((1, -1), (2, 1), (3, -1), (4, 1))):
            shifted_state["conv1.conv.weight"][channel] = sign * torch.roll(
                reference_state["conv1.conv.weight"][channel], phase, -1
            )
            shifted_state["conv2.conv.weight"][:, channel] = sign * torch.roll(
                reference_state["conv2.conv.weight"][:, channel], -phase, -1
            )

        aligned_state = align_hidden_units(
            reference_state,
            shifted_state,
            "equivariant",
            align_phases=True,
        )
        for name in reference_state:
            torch.testing.assert_close(aligned_state[name], reference_state[name])

    def test_output_ensemble_endpoints(self):
        x = torch.randn(5, 1, 8)
        model_a = build_model("non_equivariant")
        model_b = build_model("non_equivariant")
        ensemble = OutputEnsemble(model_a, model_b)

        ensemble.alpha = 0.0
        torch.testing.assert_close(ensemble(x), model_a(x))
        ensemble.alpha = 1.0
        torch.testing.assert_close(ensemble(x), model_b(x))

    def test_barrier_statistics(self):
        rows = []
        for seed_a, seed_b, peak in ((0, 1, 3.0), (0, 2, 2.0), (1, 2, 4.0)):
            for alpha, mse in ((0.0, 1.0), (0.5, peak), (1.0, 1.5)):
                rows.append(
                    {
                        "architecture": "test_model",
                        "method": "linear",
                        "seed_a": seed_a,
                        "seed_b": seed_b,
                        "alpha": alpha,
                        "test_mse": mse,
                        "equivariance_error": mse / 10.0,
                    }
                )

        pair_statistics = build_pair_statistics(rows)
        self.assertEqual(len(pair_statistics), 3)
        self.assertAlmostEqual(pair_statistics[0]["mse_barrier"], 1.5)
        summary = summarize_barriers(
            pair_statistics,
            num_bootstrap=100,
            random_seed=0,
        )
        self.assertEqual(len(summary), 4)
        self.assertEqual(summary[0]["num_seeds"], 3)
        self.assertEqual(summary[0]["num_pairs"], 3)

    def test_early_stopping_and_history_metadata(self):
        x = torch.zeros(4, 1, 8)
        y = torch.zeros_like(x)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        model = build_model("non_equivariant")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        saved_epochs = []
        history = fit(
            model=model,
            train_loader=loader,
            val_loader=loader,
            optimizer=optimizer,
            criterion=torch.nn.MSELoss(),
            device=torch.device("cpu"),
            epochs=10,
            augment=False,
            patience=2,
            checkpoint_callback=lambda epoch, _model: saved_epochs.append(epoch),
        )

        self.assertEqual(history["best_epoch"], 1)
        self.assertEqual(history["stopped_epoch"], 3)
        self.assertEqual(len(history["train_loss"]), 3)
        self.assertEqual(saved_epochs, [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
