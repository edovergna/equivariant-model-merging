import unittest
import torch
from experiments.mnist.orbit_merging import orbit_ward
from experiments.mnist.regular_ward import regular_orbit_ward
from experiments.mnist.residual_merging import canonical_regular_map, regular_map_audit

class RegularWardTests(unittest.TestCase):
    def test_matches_exhaustive_reference_for_both_groups(self):
        torch.set_num_threads(2)
        for group,order in [('C4',4),('D4',8)]:
            for seed in range(3):
                torch.manual_seed(seed)
                x=torch.randn(60,4*order,dtype=torch.float64)
                c=torch.corrcoef(x.T)
                for target in [order,2*order,3*order]:
                    reference=orbit_ward(c,target,regular_only=True,group_name=group)
                    actual=regular_orbit_ward(c,target,group)
                    torch.testing.assert_close(actual.unmerge,reference.unmerge,atol=0,rtol=0)
                    torch.testing.assert_close(actual.merge,reference.merge,atol=0,rtol=0)
                    a=torch.tensor([v['delta_standardized_sse'] for v in actual.metadata['history']])
                    b=torch.tensor([v['delta_standardized_sse'] for v in reference.metadata['history']])
                    torch.testing.assert_close(a,b)
                    regular_map_audit(canonical_regular_map(actual,group),group)

    def test_uncompressed_and_invalid_widths(self):
        c=torch.eye(16)
        torch.testing.assert_close(regular_orbit_ward(c,16,'D4').merge,c)
        with self.assertRaises(ValueError):regular_orbit_ward(c,7,'D4')

if __name__=='__main__':unittest.main()
