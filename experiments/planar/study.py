"""Representation and transport audits for planar models."""

from __future__ import annotations

from pathlib import Path

import torch
from escnn import nn as enn
from torch import nn

from training.planar import runtime as run
from experiments.planar.alignment import layer_specs

ROOT = Path(__file__).resolve().parents[2]
ATOL, RTOL = 3e-5, 3e-4


def canonical_state(model):
    previous = model.training
    model.train()
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.train(previous)
    return state


def average_states(left, right, model):
    """Average learned coordinates and BN moments; require fixed bases to agree.

    BN counters use max, not arithmetic averaging. Mixed running moments are
    only an initial condition; the report also evaluates training-only resets.
    """
    if left.keys() != right.keys():
        raise ValueError("Checkpoint schemas differ")
    parameters = set(dict(model.named_parameters()))
    result = {}
    for key, value in left.items():
        other = right[key]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(f"Checkpoint mismatch: {key}")
        if key in parameters or key.endswith(("running_mean", "running_var")):
            result[key] = torch.lerp(value, other, 0.5)
        elif key.endswith("num_batches_tracked"):
            result[key] = torch.maximum(value, other)
        else:
            if not torch.equal(value, other):
                raise ValueError(f"Fixed basis/operator buffer differs: {key}")
            result[key] = value.clone()
    return result


def representation_metadata(model):
    """Read actual escnn FieldTypes; reject layouts outside this small-CNN adapter."""
    records = []
    for name, module in model.named_modules():
        if not isinstance(module, enn.R2Conv):
            continue
        in_type, out_type = module.in_type, module.out_type
        regular = out_type.gspace.regular_repr
        if any(rep != regular for rep in out_type.representations):
            raise ValueError(f"{name}: expected only regular output fields")
        expected_input = in_type.gspace.trivial_repr if not records else regular
        if any(rep != expected_input for rep in in_type.representations):
            raise ValueError(f"{name}: unexpected input representations")
        starts = out_type.fields_start.tolist()
        ends = out_type.fields_end.tolist()
        d = regular.size
        if starts != list(range(0, out_type.size, d)) or ends != list(
            range(d, out_type.size + 1, d)
        ):
            raise ValueError(f"{name}: unsupported field/channel layout")
        records.append(
            dict(
                module=name,
                input_representations=[rep.name for rep in in_type.representations],
                output_representations=[rep.name for rep in out_type.representations],
                field_channel_slices=list(zip(starts, ends)),
                regular_action=[regular(g).tolist() for g in out_type.gspace.fibergroup.elements],
                group_elements=[str(g) for g in out_type.gspace.fibergroup.elements],
                coefficient_shape=list(module.weights.shape),
                transport="permute equal-representation coefficient blocks; verify expanded filters",
            )
        )
    if len(records) != 6:
        raise ValueError("This adapter requires the six-convolution tutorial model")
    return records


def verify_permutation_maps(model, permutations):
    """Check the explicit ZipIt maps M=1/2[I,P], U=[I;P^T] for each hidden space."""
    convolutions = [m for m in model.modules() if isinstance(m, enn.R2Conv)]
    specs, _ = layer_specs(model, "eq")
    records = []
    if len(permutations) != len(specs):
        raise ValueError("Need a permutation for every hidden space")
    for index, (spec, permutation) in enumerate(zip(specs, permutations)):
        d = convolutions[index].out_type.representations[0].size if index < 6 else 1
        channels = (permutation[:, None] * d + torch.arange(d)).flatten()
        identity = torch.eye(len(channels), dtype=torch.float64)
        p = identity.index_select(0, channels)
        m = 0.5 * torch.cat((identity, p), dim=1)
        u = torch.cat((identity, p.T), dim=0)
        torch.testing.assert_close(m @ u, identity)
        # Full-row-rank pinv: M^T (M M^T)^-1 = 2 M^T.
        torch.testing.assert_close(m @ m.T, 0.5 * identity)
        torch.testing.assert_close(u, 2 * m.T)
        commutator = 0.0
        actions = (
            [identity]
            if index == 6
            else [
                torch.as_tensor(convolutions[index].out_type.representation(g), dtype=torch.float64)
                for g in convolutions[index].out_type.gspace.fibergroup.elements
            ]
        )
        for rho in actions:
            source_rho = torch.block_diag(rho, rho)
            error_m = m @ source_rho - rho @ m
            error_u = u @ rho - source_rho @ u
            torch.testing.assert_close(error_m, torch.zeros_like(error_m), atol=1e-12, rtol=0)
            torch.testing.assert_close(error_u, torch.zeros_like(error_u), atol=1e-12, rtol=0)
            commutator = max(commutator, error_m.abs().max().item(), error_u.abs().max().item())
        records.append(
            dict(
                weight=spec.weight,
                merge_shape=list(m.shape),
                unmerge_shape=list(u.shape),
                max_intertwiner_residual=commutator,
                pseudoinverse="U = 2 M^T; M M^T = I/2",
            )
        )
    return records


@torch.inference_mode()
def verify_transport(original, transported, permutations, images):
    """Validate native coefficient transport, intertwiners, and source function."""
    representation_metadata(original)
    left = [m for m in original.modules() if isinstance(m, enn.R2Conv)]
    right = [m for m in transported.modules() if isinstance(m, enn.R2Conv)]
    residuals, commutators = [], []
    for index, (a, b, permutation) in enumerate(zip(left, right, permutations)):
        d = a.out_type.representations[0].size
        p = permutation.to(images.device)
        channels_out = (p[:, None] * d + torch.arange(d, device=images.device)).flatten()
        if index:
            previous = permutations[index - 1].to(images.device)
            channels_in = (previous[:, None] * d + torch.arange(d, device=images.device)).flatten()
        else:
            channels_in = torch.arange(a.in_type.size, device=images.device)
        expected = (
            a.expand_parameters()[0].index_select(0, channels_out).index_select(1, channels_in)
        )
        actual = b.expand_parameters()[0]
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
        residuals.append((actual - expected).abs().max().item())
        for element in a.out_type.gspace.fibergroup.elements:
            rho = torch.as_tensor(
                a.out_type.representation(element), device=images.device, dtype=images.dtype
            )
            # P rho = rho P without allocating a dense permutation matrix.
            p_rho = rho.index_select(0, channels_out)
            rho_p = rho.index_select(1, torch.argsort(channels_out))
            torch.testing.assert_close(p_rho, rho_p, atol=ATOL, rtol=RTOL)
            error = (p_rho - rho_p).abs().max()
            commutators.append(error.item())
    errors = []
    original.eval()
    transported.eval()
    for _, action in run.symmetry_actions("C4"):
        expected, actual = original(action(images)), transported(action(images))
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
        errors.append((actual - expected).abs().max().item())
    return dict(
        max_logit_abs_difference=max(errors),
        max_expanded_filter_residual=max(residuals),
        max_intertwiner_residual=max(commutators),
        atol=ATOL,
        rtol=RTOL,
    )


@torch.inference_mode()
def hidden_equivariance(model, images):
    """Compare block features with GeometricTensor.transform, including spatial action."""
    values = {}
    handles = []
    for index in range(1, 7):
        name = f"block{index}"
        handles.append(
            getattr(model, name).register_forward_hook(
                lambda _m, _i, output, key=name: values.__setitem__(key, output)
            )
        )
    previous = model.training
    model.eval()
    errors = {f"block{i}": dict(max_abs=0.0, max_relative_rms=0.0) for i in range(1, 7)}
    try:
        model(images)
        reference = {
            name: enn.GeometricTensor(value.tensor.clone(), value.type)
            for name, value in values.items()
        }
        actions = run.symmetry_actions(model.group_name)
        for element, (_, action) in zip(model.r2_act.fibergroup.elements, actions):
            rotated = enn.GeometricTensor(images, model.input_type).transform(element).tensor
            torch.testing.assert_close(rotated, action(images))
            model(rotated)
            for name, value in values.items():
                expected = reference[name].transform(element).tensor
                difference = value.tensor - expected
                errors[name]["max_abs"] = max(
                    errors[name]["max_abs"], difference.abs().max().item()
                )
                relative = (
                    difference.square().mean().sqrt()
                    / expected.square().mean().sqrt().clamp_min(1e-12)
                )
                errors[name]["max_relative_rms"] = max(
                    errors[name]["max_relative_rms"], relative.item()
                )
    finally:
        for handle in handles:
            handle.remove()
        model.train(previous)
    return dict(probe_examples=len(images), actions=len(actions), layers=errors)


class PredictionEnsemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, images):
        # evaluate() accepts logits; the log of the mean probability is normalized.
        return (
            torch.stack([m(images).softmax(-1) for m in self.models]).mean(0).clamp_min(1e-30).log()
        )
