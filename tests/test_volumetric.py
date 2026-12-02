import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common.reconstruction import fit_decoder
from training.volumetric.cube import GROUP, ORDER, ROTATIONS, act, rotate
from merging.volumetric.merge import Merged, audit_maps, invariant_moment, make_maps, moments, transport_conv
from training.volumetric.model import CubeResNet
from merging.planar.regular_ward import match_partition
from merging.planar.zipit import recalibrate_batch_norm


class VolumetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_cube_composition(self):
        self.assertEqual(ORDER, 24)
        spatial = torch.arange(27).reshape(3, 3, 3)
        for g in range(ORDER):
            self.assertEqual(float(torch.linalg.det(ROTATIONS[g].double())), 1.)
            self.assertEqual(GROUP.multiply(g, GROUP.inverse(g)), 0)
            for h in range(ORDER):
                gh = GROUP.multiply(g, h)
                self.assertTrue(torch.equal(ROTATIONS[g] @ ROTATIONS[h], ROTATIONS[gh]))
                self.assertTrue(torch.equal(rotate(rotate(spatial, h), g), rotate(spatial, gh)))
                self.assertTrue(torch.equal(
                    GROUP.left_action_indices(h)[GROUP.left_action_indices(g)],
                    GROUP.left_action_indices(gh),
                ))
    def test_regular_closure_and_rank_deficient_fit(self):
        # Three initially matching fields require coarsening an existing pair.
        correlated = torch.ones(3, 3, dtype=torch.double)
        corr = torch.kron(correlated, torch.eye(ORDER, dtype=torch.double))
        result = match_partition(corr, ORDER, group=GROUP)
        self.assertEqual(result.metadata['cluster_sizes'], [3] * ORDER)
        self.assertEqual([s['coordinate_reduction'] for s in result.metadata['history']], [24, 24])
        audit_maps(result.merge.double(), result.unmerge.double(), True)
        torch.testing.assert_close(result.merge.double(), torch.linalg.pinv(result.unmerge.double()), atol=2e-8, rtol=0)
        # A high within-field score cannot identify orientations of the same orbit.
        corr = torch.block_diag(torch.ones(ORDER, ORDER), torch.ones(ORDER, ORDER))
        result = match_partition(corr, ORDER, group=GROUP)
        self.assertEqual(result.unmerge[:ORDER].sum(0).tolist(), [1.] * ORDER)
        with self.assertRaises(ValueError):
            match_partition(corr, ORDER - 1, group=GROUP)
        zeros = torch.zeros(2 * ORDER, 2 * ORDER, dtype=torch.double)
        _, _, zero_info = fit_decoder(zeros, result.unmerge)
        self.assertEqual(zero_info['absolute_ridge'], 1e-12)
        moment = torch.outer(torch.ones(2 * ORDER, dtype=torch.double),
                             torch.ones(2 * ORDER, dtype=torch.double))
        q = invariant_moment(moment)
        m, u, info = fit_decoder(q, result.unmerge)
        self.assertGreater(info['absolute_ridge'], 0)
        torch.testing.assert_close(result.merge.double() @ u, torch.eye(ORDER, dtype=torch.double))
        audit_maps(m, u, True)

    def test_transport_with_bias_and_projection(self):
        for kernel, stride in ((3, 1), (1, 2)):
            originals = [nn.Conv3d(2, 3, kernel, padding=kernel // 2, stride=stride).double()
                         for _ in range(2)]
            m, u = torch.randn(4, 6, dtype=torch.double), torch.randn(4, 3, dtype=torch.double)
            x = torch.randn(2, 3, 5, 5, 5, dtype=torch.double)
            decoded = torch.einsum('oi,bixyz->boxyz', u, x)
            expected = torch.cat([c(y) for c, y in zip(originals, decoded.chunk(2, 1))], 1)
            expected = torch.einsum('oi,bixyz->boxyz', m, expected)
            torch.testing.assert_close(transport_conv(originals, m, u)(x), expected)

    @torch.no_grad()
    def test_sources_partials_and_full_after_bn_reset(self):
        x, y = torch.randn(4, 1, 10, 10, 10), torch.arange(4)
        models = [CubeResNet([1, 1], [1, 1], range(5)).eval() for _ in range(2)]
        exports = [model.export() for model in models]
        torch.testing.assert_close(models[0](x), exports[0](x))
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        for depth in (1, 2):
            variants, _ = make_maps(moments(exports, loader, 'cpu', 16, 23, depth), 1., 1e-4)
            for name in ('regular', 'regular_fit'):
                model = Merged(exports, variants[name], variants['regular'], depth, True)
                recalibrate_batch_norm(model, loader, 'cpu', 4, input_actions=[lambda v: v])
                model.eval()
                trace = {}
                reference = model(x[:1], trace)
                for g in range(ORDER):
                    actual = {}
                    logits = model(rotate(x[:1], g), actual)
                    for a, b in zip(logits, reference):
                        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
                    for key, value in trace.items():
                        torch.testing.assert_close(actual[key], act(value, g), atol=8e-6, rtol=5e-5)
                    if model.partial:
                        for suffix in model.heads:
                            features = trace['block.0']
                            torch.testing.assert_close(suffix.decode(act(features, g)),
                                                      act(suffix.decode(features), g), atol=3e-6, rtol=3e-5)
        for n in (10, 11):
            trace = {}
            inputs = x[:1] if n == 10 else torch.randn(1, 1, n, n, n)
            reference = models[0](inputs, trace)
            for g in range(ORDER):
                actual = {}
                torch.testing.assert_close(models[0](rotate(inputs, g), actual),
                                           reference, atol=3e-6, rtol=3e-5)
                for key, value in trace.items():
                    torch.testing.assert_close(actual[key], act(value, g), atol=5e-6, rtol=5e-5)


if __name__ == '__main__':
    unittest.main()
