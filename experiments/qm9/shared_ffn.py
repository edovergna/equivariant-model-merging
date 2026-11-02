"""One equivariant FFN with regular hidden fields and a mixed-irrep output.

The fixed PCA interface is stored in multiplicity coordinates. Its decoder
reuses the transpose of the same coefficients, without dense M/U buffers.
"""

import copy
import math
import time
import torch
from torch import nn
from matching import octahedral_fourier, equivariant_pca_maps
from multitask_model import ProjectionDiagnosticModel
from platonic_transformers.models.platoformer.linear import PlatonicLinear


class IrrepLinear(nn.Module):
    """Regular fields -> a direct sum of real irreducible representations."""

    def __init__(self, group, input_fields, copies, *, trainable=True, bias=True):
        super().__init__()
        self.G, self.input_fields = group.G, input_fields
        self.copies = {name: int(k) for name, k in copies.items()}
        basis, _ = octahedral_fourier(group)
        if set(self.copies) != set(basis):
            raise ValueError("Output multiplicities must describe all five real irrep types")
        self.dimensions = {name: b.shape[-1] for name, b in basis.items()}
        self.output_channels = sum(self.dimensions[n] * k for n, k in self.copies.items())
        for name, b in basis.items():
            self.register_buffer("basis_" + name, b.float())
            shape = (b.shape[-1] * input_fields, self.copies[name])
            weight = torch.zeros(shape)
            if trainable:
                nn.init.normal_(weight, std=1 / math.sqrt(shape[0]))
                self.register_parameter("weight_" + name, nn.Parameter(weight))
            else:
                self.register_buffer("weight_" + name, weight)
        self.bias = nn.Parameter(torch.zeros(self.copies["trivial"])) if bias else None

    def features(self, value, name):
        value = value.unflatten(-1, (self.G, self.input_fields))
        d = self.dimensions[name]
        return torch.einsum("gij,ngf->nijf", getattr(self, "basis_" + name), value).reshape(
            len(value), d, d * self.input_fields
        )

    def forward(self, value):
        outputs = []
        for name, k in self.copies.items():
            if k:
                output = self.features(value, name) @ getattr(self, "weight_" + name)
                if name == "trivial" and self.bias is not None:
                    output = output + self.bias
                outputs.append(output.flatten(1))
        return torch.cat(outputs, -1)


class IrrepProjection(IrrepLinear):
    """Fixed PCA M/U between two source regular spaces and a mixed output."""

    def __init__(self, group, source_fields, copies, merge=None):
        super().__init__(group, 2 * source_fields, copies, trainable=False, bias=False)
        self.source_fields = source_fields
        if merge is not None:
            offset = 0
            for name, k in self.copies.items():
                d = self.dimensions[name]
                block = merge[offset : offset + d * k].double().cpu()
                offset += d * k
                # Rows of Q in group/field/irrep/copy order.
                q = (
                    block.T.reshape(2, self.G, source_fields, d, k)
                    .permute(1, 0, 2, 3, 4)
                    .reshape(self.G, 2 * source_fields, d, k)
                )
                b = getattr(self, "basis_" + name).double()
                weight = torch.einsum("gij,gfik->jfk", b, q).reshape(d * 2 * source_fields, k) / d
                getattr(self, "weight_" + name).copy_(weight.float())
            if offset != merge.shape[0] or merge.shape[1] != 2 * self.G * source_fields:
                raise ValueError("PCA shape disagrees with its irrep multiplicities")

    def merge(self, left, right):
        values = torch.cat(
            [x.unflatten(-1, (self.G, self.source_fields)) for x in (left, right)], -1
        )
        return self(values.flatten(-2))

    def unmerge(self, value):
        result = value.new_zeros(len(value), self.G, self.input_fields)
        offset = 0
        for name, k in self.copies.items():
            d = self.dimensions[name]
            if k:
                coefficients = (
                    value[:, offset : offset + d * k].reshape(len(value), d, k)
                    @ getattr(self, "weight_" + name).T
                )
                result = result + torch.einsum(
                    "gij,nijf->ngf",
                    getattr(self, "basis_" + name),
                    coefficients.reshape(len(value), d, d, self.input_fields),
                )
            offset += d * k
        return [x.flatten(-2) for x in result.split(self.source_fields, -1)]

    def project(self, left, right):
        return self.unmerge(self.merge(left, right))


class SharedFFN(nn.Module):
    def __init__(self, group, input_fields, hidden_fields, copies, solid):
        super().__init__()
        self.hidden_fields = hidden_fields
        self.linear1 = PlatonicLinear(group.G * input_fields, group.G * hidden_fields, solid)
        self.activation = nn.GELU()
        self.linear2 = IrrepLinear(group, hidden_fields, copies)

    def forward(self, value):
        return self.linear2(self.activation(self.linear1(value)))


class SharedFFNModel(ProjectionDiagnosticModel):
    """Both first source FFNs are deleted; one trainable FFN replaces them.

    Source attention/norms and suffixes remain. Only the block-output PCA
    interface is used, matching the parent's single_output reference.
    """

    bundle_format = "platonic-qm9-single-ffn-v1"

    def __init__(self, sources, copies, hidden_fields, merge=None):
        super().__init__(sources, {})
        self.output_copies = dict(copies)
        fields = sources[0].net.hidden_dim // self.group.G
        self.maps["residual_1"] = IrrepProjection(self.group, fields, copies, merge)
        self.enabled = {"residual/1"}
        self.shared_ffn = SharedFFN(
            self.group, 2 * fields, hidden_fields, copies, sources[0].config.model.solid_name
        )
        for layers in self.tails:
            for name in ("linear1", "linear2", "activation"):
                delattr(layers[0], name)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.shared_ffn.parameters():
            parameter.requires_grad_(True)

    def feedforward(self, index, layers, normalized):
        if index != 0:
            return super().feedforward(index, layers, normalized)
        fields = self.maps["residual_1"].source_fields
        value = torch.cat(
            [x.unflatten(-1, (self.group.G, fields)) for x in normalized], -1
        ).flatten(-2)
        return self.shared_ffn(value)

    def finish_block(self, index, middle, updates):
        if index != 0:
            return super().finish_block(index, middle, updates)
        mapping = self.maps["residual_1"]
        return self.observe("residual/1", mapping.unmerge(mapping.merge(*middle) + updates))


@torch.no_grad()
def initialize_hidden(student, sources, features):
    """Use regular-PCA preactivation directions, in canonical regular coordinates."""
    group = student.group
    hidden_fields = student.shared_ffn.hidden_fields
    width = group.G * hidden_fields
    maps, _ = equivariant_pca_maps(
        features[0]["prehidden/0"], features[1]["prehidden/0"], group, [width]
    )
    m = maps["regular_pca"][width]["merge"]
    basis, _ = octahedral_fourier(group)
    rows, offset = m.shape[1], 0
    canonical = torch.zeros(group.G, hidden_fields, rows, dtype=torch.float64)
    for name, b in basis.items():
        d = b.shape[-1]
        count = d * d * hidden_fields
        block = m[offset : offset + count].reshape(d, d, hidden_fields, rows)
        canonical += torch.einsum("gij,ijfs->gfs", b, block)
        offset += count
    canonical = canonical.flatten(0, 1)
    layers = [source.net.layers[0].linear1 for source in sources]
    original = torch.block_diag(*[layer.get_weight().double() for layer in layers])
    input_fields = layers[0].in_channels
    permutation = (
        torch.arange(2 * group.G * input_fields)
        .reshape(2, group.G, input_fields)
        .permute(1, 0, 2)
        .flatten()
    )
    weight = (canonical @ original)[:, permutation]
    bias = canonical @ torch.cat([layer.bias.double().repeat(group.G) for layer in layers])
    e = int(torch.where((group.cayley_table == torch.arange(group.G)[None]).all(1))[0].item())
    target = student.shared_ffn.linear1
    target.kernel.copy_(
        weight.reshape(group.G, hidden_fields, group.G, 2 * input_fields)[:, :, e, :]
    )
    target.bias.copy_(bias.reshape(group.G, hidden_fields)[e])
    torch.testing.assert_close(target.get_weight().double(), weight, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(
        target.bias.double().expand(group.G, -1),
        bias.reshape(group.G, hidden_fields),
        atol=2e-6,
        rtol=2e-5,
    )


@torch.no_grad()
def training_examples(sources, features, mapping, device):
    fields = mapping.source_fields
    inputs = torch.cat([f["norm2/0"] for f in features], -1).flatten(1).to(device)
    updates = []
    for source, f in zip(sources, features):
        layer = source.net.layers[0].linear2.to(device)
        updates.append(layer(f["hidden/0"].flatten(1).to(device)))
        layer.cpu()
    mapping.to(device)
    target = mapping.merge(*updates)
    mapping.cpu()
    assert inputs.shape[-1] == 2 * mapping.G * fields
    return inputs, target


@torch.no_grad()
def fit_output(ffn, inputs, target, ridge=1e-5):
    """Constrained ridge least squares; one multiplicity matrix per irrep."""
    hidden = ffn.activation(ffn.linear1(inputs))
    offset = 0
    for name, k in ffn.linear2.copies.items():
        d = ffn.linear2.dimensions[name]
        if k:
            x = ffn.linear2.features(hidden, name).reshape(-1, d * ffn.hidden_fields).double()
            y = target[:, offset : offset + d * k].reshape(-1, k).double()
            if name == "trivial":
                x = torch.cat((x, torch.ones(len(x), 1, device=x.device, dtype=x.dtype)), -1)
            moment = x.T @ x / len(x)
            penalty = ridge * moment.diag().mean().clamp_min(1e-12)
            regularizer = torch.eye(moment.shape[0], device=x.device, dtype=x.dtype) * penalty
            if name == "trivial":
                regularizer[-1, -1] = 0
            weight = torch.linalg.solve(moment + regularizer, x.T @ y / len(x))
            if name == "trivial":
                ffn.linear2.bias.copy_(weight[-1])
                weight = weight[:-1]
            getattr(ffn.linear2, "weight_" + name).copy_(weight)
        offset += d * k


def distill(ffn, fit, holdout, *, steps=1000, batch_size=128, seed=20261029):
    """Fit only the shared FFN; select by held-out training reconstruction."""
    inputs, target = fit
    val_inputs, val_target = holdout
    scale = target.square().mean().clamp_min(1e-12)
    rng = torch.Generator(device=inputs.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(ffn.parameters(), lr=1e-3, weight_decay=1e-6)

    @torch.no_grad()
    def evaluate():
        return float(
            (ffn(val_inputs) - val_target).square().mean()
            / val_target.square().mean().clamp_min(1e-12)
        )

    best_loss, best_step = evaluate(), 0
    best = copy.deepcopy(ffn.state_dict())
    history = [{"step": 0, "holdout_relative_mse": best_loss}]
    stale, started = 0, time.perf_counter()
    for step in range(1, steps + 1):
        indices = torch.randint(
            len(inputs), (min(batch_size, len(inputs)),), generator=rng, device=inputs.device
        )
        optimizer.zero_grad(set_to_none=True)
        loss = (ffn(inputs[indices]) - target[indices]).square().mean() / scale
        if not torch.isfinite(loss):
            raise RuntimeError("Shared FFN distillation became nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ffn.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == steps:
            value = evaluate()
            history.append(
                {
                    "step": step,
                    "fit_batch_relative_mse": float(loss.detach()),
                    "holdout_relative_mse": value,
                }
            )
            if value < best_loss:
                best_loss, best_step, best, stale = value, step, copy.deepcopy(ffn.state_dict()), 0
            else:
                stale += 1
            if stale >= 5:
                break
    ffn.load_state_dict(best)
    return {
        "selected_step": best_step,
        "steps_completed": step,
        "holdout_relative_mse": best_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "history": history,
    }


def resources(model):
    parameters = sum(p.numel() for p in model.parameters())
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return {
        "parameters": parameters,
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "parameter_and_buffer_bytes": parameter_bytes + buffer_bytes,
    }
