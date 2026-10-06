"""Small finite-group utilities for regular-representation model merging."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FiniteGroup:
    """A finite group represented by an integer multiplication table."""

    name: str
    multiplication: torch.Tensor
    identity: int = 0

    def __post_init__(self):
        table = torch.as_tensor(self.multiplication, dtype=torch.long).clone()
        if table.ndim != 2 or table.shape[0] != table.shape[1] or table.shape[0] < 1:
            raise ValueError("A group multiplication table must be nonempty and square")
        order = table.shape[0]
        if table.min().item() < 0 or table.max().item() >= order:
            raise ValueError("Group multiplication table is not closed")
        if not 0 <= self.identity < order:
            raise ValueError("Group identity is outside the multiplication table")
        elements = torch.arange(order)
        if not torch.equal(table[self.identity], elements) or not torch.equal(
                table[:, self.identity], elements):
            raise ValueError("Declared group identity is invalid")
        left = table[table[:, :, None], elements[None, None, :]]
        right = table[elements[:, None, None], table[None, :, :]]
        if not torch.equal(left, right):
            raise ValueError("Multiplication table is not associative")
        inverses = torch.empty(order, dtype=torch.long)
        for element in range(order):
            candidates = torch.where(
                (table[element] == self.identity)
                & (table[:, element] == self.identity)
            )[0]
            if len(candidates) != 1:
                raise ValueError(f"Element {element} does not have a unique inverse")
            inverses[element] = candidates[0]
        object.__setattr__(self, "multiplication", table)
        object.__setattr__(self, "inverses", inverses)

    @property
    def order(self):
        return self.multiplication.shape[0]

    def multiply(self, left: int, right: int) -> int:
        return int(self.multiplication[left, right])

    def inverse(self, element: int) -> int:
        return int(self.inverses[element])

    def right_action_indices(self, element: int) -> torch.Tensor:
        """Indices for ``(T_q f)[h] = f[h q^{-1}]``."""
        inverse = self.inverse(element)
        return self.multiplication[:, inverse].clone()

    def left_action_indices(self, element: int) -> torch.Tensor:
        """Indices for ``(L_g f)[h] = f[g^{-1} h]``."""
        inverse = self.inverse(element)
        return self.multiplication[inverse].clone()

    @staticmethod
    def permutation_matrix(indices: torch.Tensor) -> torch.Tensor:
        order = len(indices)
        matrix = torch.zeros(order, order)
        matrix[torch.arange(order), indices] = 1.0
        return matrix

    def right_regular_matrix(self, element: int) -> torch.Tensor:
        return self.permutation_matrix(self.right_action_indices(element))

    def left_regular_matrix(self, element: int) -> torch.Tensor:
        return self.permutation_matrix(self.left_action_indices(element))


def cyclic_group(order: int) -> FiniteGroup:
    if order < 1:
        raise ValueError("Cyclic group order must be positive")
    elements = torch.arange(order)
    return FiniteGroup(f"C{order}", (elements[:, None] + elements[None, :]) % order)


def dihedral_group(rotations: int) -> FiniteGroup:
    """Return D_n with elements ``r^k s^f`` encoded as ``k + n*f``."""
    if rotations < 2:
        raise ValueError("A dihedral group needs at least two rotations")
    order = 2 * rotations
    table = torch.empty(order, order, dtype=torch.long)
    for left in range(order):
        left_rotation, left_flip = left % rotations, left // rotations
        for right in range(order):
            right_rotation, right_flip = right % rotations, right // rotations
            rotation = (left_rotation + (-1 if left_flip else 1) * right_rotation) % rotations
            flip = left_flip ^ right_flip
            table[left, right] = rotation + rotations * flip
    return FiniteGroup(f"D{rotations}", table)


def planar_group(name: str) -> FiniteGroup:
    name = name.upper()
    if name == "C4":
        return cyclic_group(4)
    if name == "D4":
        return dihedral_group(4)
    raise ValueError(f"Unsupported planar symmetry group: {name}")
