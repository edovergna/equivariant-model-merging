"""Noncommutative group conventions, regular maps, and native residual source gates."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from experiments.planar.finite_group import planar_group
from experiments.planar.residual import build_residual_model, check_model, load_config
from experiments.planar import residual_merging as r
from experiments.planar.orbit_merging import orbit_ward, fit_equivariant_decoder
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import ZipMap


class D4ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_native_group_conventions_source_gradient_and_reload(self):
        config = load_config(Path('configs/cifar10/stage3_residual_d4_matched.json'))
        config['architecture']['fields'] = [1, 2, 4]
        model, metadata = build_residual_model(config['architecture'], group='D4')
        self.assertEqual(metadata['scalar_widths'], [8, 16, 32])
        group = planar_group('D4')
        elements = list(model.gspace.fibergroup.elements)
        actions = r.regular_actions(8, 'D4')
        spatial = [f for _, f in symmetry_actions('D4')]
        probe = torch.arange(25).reshape(1, 1, 5, 5)
        for g in range(8):
            native = torch.tensor(model.gspace.regular_repr(elements[g]), dtype=torch.float32)
            torch.testing.assert_close(native, actions[g], atol=1e-6, rtol=0)
            for h in range(8):
                torch.testing.assert_close(actions[g] @ actions[h], actions[group.multiply(g, h)], atol=0, rtol=0)
                torch.testing.assert_close(spatial[g](spatial[h](probe)), spatial[group.multiply(g, h)](probe))
        self.assertFalse(torch.equal(actions[1] @ actions[4], actions[4] @ actions[1]))
        data = TensorDataset(torch.randn(5, 3, 33, 33), torch.arange(5))
        with tempfile.TemporaryDirectory() as directory, patch('experiments.planar.residual.task_datasets',
            return_value=({t: data for t in ('a', 'b')}, {t: data for t in ('a', 'b')}, {})):
            path = Path(directory) / 'native'
            check_model(config, path, Path(directory), torch.device('cpu'))
            self.assertTrue(json.loads((path / 'checks.json').read_text())['passed'])

    def test_regular_fitting_and_noncommutative_block_structure(self):
        torch.manual_seed(704)
        values = torch.randn(128, 32) @ torch.randn(32, 32)
        record = dict(sum=values.double().sum(0), product=values.double().T @ values.double(), count=len(values))
        corr = r.study.similarities(record, 'D4')[0]
        equal = r.canonical_regular_map(orbit_ward(corr, 16, regular_only=True, group_name='D4'), 'D4')
        fitted = fit_equivariant_decoder(record, equal, 'D4', 1., 1e-4)
        for mapping in (equal, fitted):
            audit = r.regular_map_audit(mapping, 'D4')
            self.assertEqual(audit['output_orbit_sizes'], [8, 8])
            self.assertLess(audit['intertwiner_max_error'], 2e-6)
        # A left rotation commutes with the rotation generator but fails reflection:
        # the full audit must reject this C4-only candidate.
        left = r.regular_actions(8, 'D4')[1]
        wrong = ZipMap(left, left.T, {})
        with self.assertRaises(AssertionError):
            r.regular_map_audit(wrong, 'D4')


if __name__ == '__main__':
    unittest.main()
