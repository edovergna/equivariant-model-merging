"""Structural tests for the native escnn Stage 1 adapter."""

import unittest

import torch

from common.runtime import seed_everything
from experiments.planar.alignment import apply_permutations, layer_specs
from experiments.planar.models import build_model
from experiments.planar.study import (
    average_states,
    canonical_state,
    hidden_equivariance,
    representation_metadata,
    verify_permutation_maps,
    verify_transport,
)


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_native_transport_and_hidden_action_after_bn_update(self):
        seed_everything(17)
        model = build_model("eq", 0.125, "C4")[0]
        images = torch.randn(4, 1, 29, 29)
        model(images)  # Non-default running moments must also be transported.
        state = canonical_state(model)
        specs, final = layer_specs(model, "eq")
        permutations = [torch.randperm(spec.units) for spec in specs]
        transformed = build_model("eq", 0.125, "C4")[0]
        transformed.load_state_dict(
            apply_permutations(state, specs, final, permutations), strict=True
        )
        checks = verify_transport(model, transformed, permutations, images)
        self.assertLess(checks["max_expanded_filter_residual"], 1e-5)
        self.assertLess(checks["max_intertwiner_residual"], 1e-7)
        self.assertEqual(len(verify_permutation_maps(model, permutations)), 7)
        measured = hidden_equivariance(transformed, images)
        self.assertLess(max(v["max_relative_rms"] for v in measured["layers"].values()), 1e-4)
        self.assertEqual(len(representation_metadata(model)), 6)

    def test_duplicate_average_is_exact_and_fixed_basis_changes_are_rejected(self):
        model = build_model("eq", 0.125, "C4")[0]
        state = canonical_state(model)
        averaged = average_states(state, state, model)
        self.assertTrue(all(torch.equal(state[key], averaged[key]) for key in state))
        # Basis buffers are not trainable coefficients; never silently average them.
        parameters = set(dict(model.named_parameters()))
        fixed = next(
            key
            for key, value in state.items()
            if key not in parameters
            and value.is_floating_point()
            and not key.endswith(("running_mean", "running_var"))
        )
        changed = {**state, fixed: state[fixed] + 1}
        with self.assertRaisesRegex(ValueError, "Fixed basis"):
            average_states(state, changed, model)

    def test_layerwise_wrong_permutation_is_detected(self):
        seed_everything(3)
        model = build_model("eq", 0.125, "C4")[0]
        state = canonical_state(model)
        specs, final = layer_specs(model, "eq")
        permutations = [torch.arange(spec.units) for spec in specs]
        permutations[0] = permutations[0].flip(0)
        changed = apply_permutations(state, specs, final, permutations)
        # Undo only the dependent layer's input transport: an equivariant but
        # function-changing mistake that a final invariance check cannot catch.
        changed[specs[1].weight] = state[specs[1].weight]
        wrong = build_model("eq", 0.125, "C4")[0]
        wrong.load_state_dict(changed, strict=True)
        with self.assertRaises(AssertionError):
            verify_transport(model, wrong, permutations, torch.randn(2, 1, 29, 29))


if __name__ == "__main__":
    unittest.main()
