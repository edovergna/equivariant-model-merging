"""Baseline IDs and algebra shared by finite-group evaluation adapters."""
from dataclasses import dataclass

import torch
from scipy.optimize import linear_sum_assignment


STANDING_PROTOCOL = 'standing-20261201'
FULL_SHARING_ONLY = frozenset(('weight_avg', 'equiv_align_avg'))

REQUIRED = (
    'source_a', 'source_b', 'ensemble', 'zipit', 'weight_avg',
    'equiv_align_avg', 'zipit_project', 'equizipit', 'equizipit_fit',
)
STRUCTURED = frozenset(('source_a', 'source_b', 'ensemble', 'weight_avg',
                        'equiv_align_avg', 'zipit_project', 'zipit_fit_project',
                        'equizipit', 'equizipit_fit'))


def depth_exclusion(method, shared_blocks, total_blocks):
    if method in FULL_SHARING_ONLY and shared_blocks < total_blocks:
        return 'This averaging baseline applies to full backbone sharing only'
    return None


def preflight(methods):
    if len(set(methods)) != len(methods) or set(REQUIRED) - set(methods):
        raise ValueError(f'Incomplete or duplicate evaluation methods: {methods}')


def complete_rows(rows, expected=None):
    actual = [row['method'] for row in rows]
    if expected is None:
        preflight(actual)
    elif actual != list(expected):
        raise ValueError(f'Unexpected selected evaluation rows: {actual}')
    for row in rows:
        status = row['status']
        if status == 'complete':
            continue
        if status not in ('not_applicable', 'blocked', 'failed') or not row.get('reason'):
            raise ValueError(f'Invalid evaluation status: {row}')
    return all(row['status'] in ('complete', 'not_applicable') for row in rows)


def pulls(group, width, device=None):
    if width is None:
        return [None] * group.order
    if width % group.order:
        raise ValueError('Expected a width containing whole regular fields')
    fields = torch.arange(width // group.order)[:, None] * group.order
    return [(fields + group.left_action_indices(g)).flatten().to(device) for g in range(group.order)]


def field_alignment(correlation, group):
    """Maximum assignment over all right alignments, scoring every orientation."""
    order = group.order
    width = len(correlation)
    if correlation.shape != (width, width) or width % order or not torch.isfinite(correlation).all():
        raise ValueError('Expected a finite A-by-B correlation matrix for equal regular widths')
    fields = width // order
    cross = correlation.detach().double().cpu().reshape(fields, order, fields, order)
    index = torch.arange(order)
    scores = torch.stack([cross[:, index, :, group.multiplication[:, g]].mean(0)
                          for g in range(order)])
    values, phases = scores.max(0)
    rows, cols = linear_sum_assignment(values.numpy(), maximize=True)
    choice = phases[rows, cols]
    permutation = (order * torch.as_tensor(cols)[:, None]
                   + group.multiplication[:, choice].T).flatten()
    if not torch.equal(permutation.sort().values, torch.arange(width)):
        raise AssertionError('Alignment is not a channel permutation')
    for rho in pulls(group, width):
        if not torch.equal(permutation[rho], rho[permutation]):
            raise AssertionError('Alignment fails the intertwining identity')
    return permutation, dict(source_b_field=cols.tolist(), right_element=choice.tolist(),
                             mean_signed_pearson=float(values[rows, cols].mean()))


@dataclass(frozen=True)
class OperatorProjection:
    group: object
    spatial: tuple

    def operator(self, weight, *, input_regular, output_regular):
        """Reynolds average of expanded kernels or channel matrices."""
        if weight.ndim < 2 or len(self.spatial) != self.group.order:
            raise ValueError('Invalid operator or spatial action list')
        outputs = pulls(self.group, len(weight) if output_regular else None, weight.device)
        inputs = pulls(self.group, weight.shape[1] if input_regular else None, weight.device)
        wide = weight.double()
        result = torch.zeros_like(wide)
        for out, inp, spatial in zip(outputs, inputs, self.spatial):
            value = spatial(wide) if wide.ndim > 2 else wide
            if value.shape != wide.shape:
                raise ValueError('Kernel support is not invariant under this action')
            if out is not None:
                value = value.index_select(0, out)
            if inp is not None:
                value = value.index_select(1, inp)
            result += value
        return (result / self.group.order).to(weight)

    def bias(self, bias, *, regular):
        if bias is None or not regular:
            return bias
        values = bias.double().reshape(-1, self.group.order)
        return values.mean(1, keepdim=True).expand_as(values).reshape_as(bias).to(bias)
