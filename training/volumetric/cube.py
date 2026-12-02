"""Proper cube rotations. Tensor spatial axes and physical coordinates are x,y,z."""
from functools import lru_cache
from itertools import permutations, product

import torch

from experiments.planar.finite_group import FiniteGroup


@lru_cache(None)
def geometry():
    identity = torch.eye(3, dtype=torch.long)
    elements = [identity]
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            matrix = identity[list(axes)] * torch.tensor(signs)[:, None]
            if round(float(torch.linalg.det(matrix.double()))) == 1 and not torch.equal(matrix, identity):
                elements.append(matrix)
    key = lambda matrix: tuple(matrix.flatten().tolist())
    lookup = {key(matrix): i for i, matrix in enumerate(elements)}
    table = [[lookup[key(a @ b)] for b in elements] for a in elements]
    transforms = [(tuple(matrix.abs().argmax(1).tolist()),
                   tuple(i for i, sign in enumerate(matrix.sum(1)) if sign < 0))
                  for matrix in elements]
    assert len(elements) == 24
    return FiniteGroup('O', table), torch.stack(elements), transforms


GROUP, ROTATIONS, TRANSFORMS = geometry()
ORDER = GROUP.order


def rotate(x, g):
    axes, flips = TRANSFORMS[g]
    leading = x.ndim - 3
    x = x.permute(*range(leading), *(leading + axis for axis in axes))
    return x.flip(tuple(leading + axis for axis in flips)) if flips else x


@lru_cache(None)
def rotation_group(name='O'):
    """Return a lattice rotation group and its indices in the cube action table."""
    if name == 'O':
        return GROUP, tuple(range(ORDER))
    if name == 'D4':
        # Stabilizer of the unoriented vertical axis in the proper cube group.
        chosen = tuple(i for i, r in enumerate(ROTATIONS) if abs(int(r[2, 2])) == 1)
        expected = 8
    elif name == 'T':
        # Stabilizer of the four cube vertices whose coordinate product is +1.
        chosen = tuple(i for i, r in enumerate(ROTATIONS) if int(r.sum(1).prod()) == 1)
        expected = 12
    else:
        raise ValueError(f'Unsupported lattice rotation group: {name}')
    if len(chosen) != expected:
        raise AssertionError(f'Incorrect subgroup size for {name}')
    lookup = {g: i for i, g in enumerate(chosen)}
    table = [[lookup[GROUP.multiply(a, b)] for b in chosen] for a in chosen]
    return FiniteGroup(name, table), chosen


def channel_indices(width, g, device=None, group=GROUP):
    order = group.order
    if width % order:
        raise ValueError('Expected complete regular fields')
    return (order * torch.arange(width // order)[:, None] + group.left_action_indices(g)).flatten().to(device)


def act(x, g, group_name='O'):
    group, rotations = rotation_group(group_name)
    return rotate(x, rotations[g]).index_select(1, channel_indices(x.shape[1], g, x.device, group))
