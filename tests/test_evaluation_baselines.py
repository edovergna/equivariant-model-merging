import unittest

import torch
from torch.nn.functional import conv2d

from common.evaluation_baselines import OperatorProjection, REQUIRED, complete_rows, depth_exclusion, field_alignment, pulls
from experiments.planar.finite_group import planar_group
from training.planar.runtime import symmetry_actions


class EvaluationBaselinesTests(unittest.TestCase):
    def test_alignment_scores_and_commutes_for_noncommutative_group(self):
        group = planar_group('D4')
        expected = torch.cat((8 + group.multiplication[:, 5], group.multiplication[:, 1]))
        correlation = torch.zeros(16, 16)
        correlation[torch.arange(16), expected] = 1.
        actual, info = field_alignment(correlation, group)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(info['mean_signed_pearson'], 1.)
        # Reindex a two-operator network including per-coordinate affine parameters.
        w, head = torch.randn(16, 16, dtype=torch.double), torch.randn(5, 16, dtype=torch.double)
        offset, scale = torch.randn(16, dtype=torch.double), torch.randn(16, dtype=torch.double)
        x = torch.randn(2, 16, dtype=torch.double)
        expected = ((x @ w.T) * scale + offset).relu() @ head.T
        actual_result = ((x[:, actual] @ w[actual][:, actual].T) * scale[actual] + offset[actual]).relu()
        torch.testing.assert_close(actual_result @ head[:, actual].T, expected)

    def test_kernel_projection_requires_spatial_action(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        group = planar_group('C4')
        actions = tuple(fn for _, fn in symmetry_actions('C4'))
        projection = OperatorProjection(group, actions)
        channel_only = OperatorProjection(group, (lambda x: x,) * group.order)
        w = torch.randn(8, 4, 3, 3, dtype=torch.double)
        bias = projection.bias(torch.randn(8, dtype=torch.double), regular=True)
        weights = projection.operator(w, input_regular=True, output_regular=True)
        torch.testing.assert_close(projection.operator(weights, input_regular=True, output_regular=True), weights)
        other = projection.operator(-2*w, input_regular=True, output_regular=True)
        mean = (weights + other) / 2
        torch.testing.assert_close(projection.operator(mean, input_regular=True, output_regular=True), mean)
        x = torch.randn(2, 4, 9, 9, dtype=torch.double)
        incoming, outgoing = pulls(group, 4), pulls(group, 8)
        y = conv2d(x, weights, bias, padding=1)
        for g, action in enumerate(actions):
            rotated = conv2d(action(x)[:, incoming[g]], weights, bias, padding=1)
            torch.testing.assert_close(rotated, action(y)[:, outgoing[g]])
        bad = channel_only.operator(w, input_regular=True, output_regular=True)
        lhs = conv2d(actions[1](x)[:, incoming[1]], bad, padding=1)
        rhs = actions[1](conv2d(x, bad, padding=1))[:, outgoing[1]]
        self.assertGreater(float((lhs-rhs).abs().max()), .1)

    def test_averaging_baselines_require_full_sharing(self):
        for shared, total in ((3, 9), (7, 16)):
            rows = []
            for method in REQUIRED:
                reason = depth_exclusion(method, shared, total)
                if method in ('weight_avg', 'equiv_align_avg'):
                    self.assertTrue(reason)
                else:
                    self.assertIsNone(reason)
                self.assertIsNone(depth_exclusion(method, total, total))
                rows.append(dict(method=method, status='not_applicable' if reason else 'complete', reason=reason))
            self.assertTrue(complete_rows(rows))

    def test_method_preflight_and_explanatory_statuses(self):
        rows = [dict(method=method, status='complete') for method in REQUIRED]
        self.assertTrue(complete_rows(rows))
        with self.assertRaises(ValueError):
            complete_rows(rows[1:])
        rows[0].update(status='blocked', reason='missing source')
        self.assertFalse(complete_rows(rows))


if __name__ == '__main__':
    unittest.main()
