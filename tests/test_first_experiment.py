import unittest

import torch

from interpolate import interpolate_state_dict
from main import build_model, make_loaders
from utils import count_parameters


class FirstExperimentTests(unittest.TestCase):
    def test_models_match_parameter_budget_and_shape(self):
        x = torch.randn(4, 1, 8)
        for architecture in ("equivariant", "non_equivariant"):
            with self.subTest(architecture=architecture):
                model = build_model(architecture)
                self.assertEqual(count_parameters(model), 128)
                self.assertEqual(model(x).shape, x.shape)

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


if __name__ == "__main__":
    unittest.main()
