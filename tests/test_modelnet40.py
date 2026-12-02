import unittest

import numpy as np
import torch

from training.volumetric.cube import ROTATIONS, rotate
from experiments.modelnet40.data import plan_splits, read_off, surface_density


class ModelNet40Tests(unittest.TestCase):
    def test_reads_polygon_off_with_glued_header(self):
        vertices, faces = read_off(b'OFF4 1 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3\n')
        self.assertEqual(vertices.shape, (4,3))
        np.testing.assert_array_equal(faces, [[0,1,2],[0,2,3]])
        with self.assertRaises(ValueError):
            read_off(b'OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 3\n')

    def test_surface_density_matches_cube_rotations(self):
        vertices = np.array([[0.,0.,0.],[1.,0.2,0.],[0.2,0.7,0.1],[0.1,0.1,0.4]])
        faces = np.array([[0,1,2],[1,2,3],[0,2,3]])
        density = surface_density(vertices,faces,12,2048,42)
        np.testing.assert_array_equal(density,surface_density(vertices,faces,12,2048,42))
        for g, matrix in enumerate(ROTATIONS.numpy()):
            other = surface_density(vertices@matrix.T,faces,12,2048,42)
            np.testing.assert_allclose(other,rotate(torch.from_numpy(density),g),atol=2e-7)

    def test_disjoint_tasks_and_validation_holdout(self):
        members={(f'class_{c:02d}',f'{i}.off'):f'{c}/train/{i}.off'
                 for c in range(40) for i in range(4+c%3)}
        names, split, tasks = plan_splits(members,42,.15)
        self.assertEqual((len(names),list(map(len,tasks))),(40,[20,20]))
        self.assertEqual(sorted(tasks[0]+tasks[1]),list(range(40)))
        left = {name for name,_ in split['train']}
        right = {name for name,_ in split['validation']}
        self.assertFalse(left&right)
        self.assertEqual(left|right,set(members.values()))
        self.assertEqual({y for _,y in split['validation']},set(range(40)))
        self.assertEqual((names,split,tasks),plan_splits(members,42,.15))


if __name__ == '__main__':
    unittest.main()
