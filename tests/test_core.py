import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from main import build_model
from train import train_epoch
from utils import (
    augment_batch,
    count_parameters,
    equivariance_error,
    generate_dataset,
    set_seed,
)


class CoreTests(unittest.TestCase):
    def test_models_have_matching_parameter_counts_and_output_shapes(self):
        x, _ = generate_dataset(n_samples=4, signal_length=8)

        for model_name in ("equivariant", "non_equivariant"):
            with self.subTest(model=model_name):
                model = build_model(model_name)
                self.assertEqual(count_parameters(model), 128)
                self.assertEqual(model(x).shape, x.shape)

    def test_generated_task_is_shift_equivariant(self):
        set_seed(0)
        x, y = generate_dataset(n_samples=4, signal_length=8)
        shifted_x = torch.roll(x, shifts=1, dims=-1)

        shifted_y = torch.zeros_like(y)
        for i in range(shifted_x.shape[-1]):
            shifted_y[:, :, i] = torch.tanh(
                shifted_x[:, :, i]
                + 0.5 * shifted_x[:, :, (i - 1) % shifted_x.shape[-1]]
                - 0.25 * shifted_x[:, :, (i + 1) % shifted_x.shape[-1]]
            )

        torch.testing.assert_close(shifted_y, torch.roll(y, shifts=1, dims=-1))

    def test_equivariant_model_has_zero_shift_error(self):
        x, y = generate_dataset(n_samples=16, signal_length=8)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        error = equivariance_error(
            build_model("equivariant"), loader, torch.device("cpu")
        )
        self.assertLess(error, 1e-12)

    def test_augmentation_preserves_dtype_and_expands_batch(self):
        x = torch.randn(3, 1, 8, dtype=torch.float64)
        y = torch.randn_like(x)
        x_augmented, y_augmented = augment_batch(x, y)

        self.assertEqual(x_augmented.shape, (24, 1, 8))
        self.assertEqual(y_augmented.shape, (24, 1, 8))
        self.assertEqual(x_augmented.dtype, x.dtype)
        self.assertEqual(x_augmented.device, x.device)

    def test_augmented_training_loss_has_correct_scale(self):
        x = torch.zeros(2, 1, 8)
        y = torch.ones_like(x)
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        model = build_model("non_equivariant")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

        loss = train_epoch(
            model,
            loader,
            optimizer,
            torch.nn.MSELoss(),
            torch.device("cpu"),
            augment=True,
        )

        self.assertAlmostEqual(loss, 1.0)


if __name__ == "__main__":
    unittest.main()
