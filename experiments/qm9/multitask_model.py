"""Two scalar-property heads with a genuinely shared Platonic encoder prefix."""

import copy
import torch
from torch import nn
from runtime import qm9
from coordinate_maps import FieldMap, absorb_linear
from platonic_transformers.models.platoformer.io import lift, pool, to_scalars_vectors
from platonic_transformers.models.platoformer.utils import scatter_add


class MultiTaskModel(nn.Module):
    def __init__(self, sources, merged, shared_blocks):
        super().__init__()
        if len(sources) != 2:
            raise ValueError("Expected two property specialists")
        depth = len(sources[0].net.layers)
        if not 0 <= shared_blocks <= depth:
            raise ValueError("Invalid shared prefix depth")
        for model in sources + [merged]:
            net = model.net
            if (
                net.dense_mode
                or net.interaction_radius is not None
                or net.local_global
                or net._edge_conv_patchifier is not None
                or net.chgspin_layerwise
                or net.chgspin_film
                or net.scalar_task_level != "graph"
                or net.output_dim != 1
                or net.ape is None
            ):
                raise ValueError("Unsupported pilot architecture")
        if sources[0].config.model != sources[1].config.model:
            raise ValueError("Architecture mismatch")
        torch.testing.assert_close(
            sources[0].avg_num_nodes, sources[1].avg_num_nodes, atol=0, rtol=0
        )
        self.configs = [copy.deepcopy(model.config.to_dict()) for model in sources]
        self.tasks = [model.config.dataset.target for model in sources]
        self.shared_blocks = shared_blocks
        self.group = sources[0].net.group
        self.mean_aggregation = sources[0].net.mean_aggregation
        self.use_k_hot = sources[0].config.dataset.use_k_hot_encoding
        self.register_buffer(
            "khot_embedding_tensor",
            sources[0].khot_embedding_tensor.clone() if self.use_k_hot else None,
        )
        self.register_buffer("shifts", torch.stack([model.shift for model in sources]).clone())
        self.register_buffer("scales", torch.stack([model.scale for model in sources]).clone())
        self.register_buffer("avg_num_nodes", sources[0].avg_num_nodes.clone())
        self.shared_embedder = copy.deepcopy(merged.net.x_embedder) if shared_blocks else None
        self.shared_ape = copy.deepcopy(merged.net.ape) if shared_blocks else None
        self.shared_layers = nn.ModuleList(copy.deepcopy(list(merged.net.layers[:shared_blocks])))
        self.embedders = nn.ModuleList(
            [] if shared_blocks else [copy.deepcopy(model.net.x_embedder) for model in sources]
        )
        self.apes = nn.ModuleList(
            [] if shared_blocks else [copy.deepcopy(model.net.ape) for model in sources]
        )
        self.tails = nn.ModuleList(
            [
                nn.ModuleList(copy.deepcopy(list(model.net.layers[shared_blocks:])))
                for model in sources
            ]
        )
        self.heads = nn.ModuleList([copy.deepcopy(model.net.scalar_readout) for model in sources])

    def forward(self, graph):
        x = graph.x
        if self.use_k_hot:
            x = torch.cat((self.khot_embedding_tensor[x[:, :5].argmax(-1)], x[:, -5:]), -1)
        counts = scatter_add(
            torch.ones_like(graph.pos[:, :1]), graph.batch, dim_size=graph.batch.max().item() + 1
        )
        centers = (
            scatter_add(graph.pos, graph.batch, dim_size=graph.batch.max().item() + 1) / counts
        )
        pos = graph.pos - centers[graph.batch]
        lifted = lift(x, None, self.group)
        common = None
        if self.shared_blocks:
            common = self.shared_embedder(lifted) + self.shared_ape(pos)
            for layer in self.shared_layers:
                common = layer(common, pos, batch=graph.batch, avg_num_nodes=self.avg_num_nodes)
        branch_inputs = self.split_common(common)
        outputs = []
        for task, (layers, head) in enumerate(zip(self.tails, self.heads)):
            h = (
                branch_inputs[task]
                if self.shared_blocks
                else self.embedders[task](lifted) + self.apes[task](pos)
            )
            for layer in layers:
                h = layer(h, pos, batch=graph.batch, avg_num_nodes=self.avg_num_nodes)
            h = pool(h, graph.batch, None, self.avg_num_nodes, False, self.mean_aggregation)
            scalar = to_scalars_vectors(head(h), 1, 0, self.group)[0].squeeze(-1)
            outputs.append(scalar * self.scales[task] + self.shifts[task])
        return torch.stack(outputs, -1)

    def split_common(self, common):
        return common, common


class ProjectionDiagnosticModel(MultiTaskModel):
    """Run intact specialists in parallel, inserting selected U M projections.

    With all residual and pre-GELU projections enabled this is the expanded
    reference for GraphZipitModel, rather than a new merging algorithm.
    """

    def __init__(self, sources, specifications):
        super().__init__(sources, sources[0], 0)
        if any(
            layer.swiglu or layer.gamma_1 is not None or layer.gamma_2 is not None
            for layers in self.tails
            for layer in layers
        ):
            raise ValueError("Requires the pilot GELU FFN without LayerScale")
        self.maps = nn.ModuleDict(
            {
                name.replace("/", "_"): FieldMap(
                    self.group, spec["source_fields"], spec["clusters"]
                )
                for name, spec in specifications.items()
                if not name.startswith(("norm1/", "norm2/"))
            }
        )
        self.enabled = set()
        self.statistics = {}
        self.record_statistics = True
        self.capture_nodes = False
        self.captured = {}

    def observe(self, name, values):
        if self.capture_nodes:
            self.captured[name] = [v.detach().float().cpu().clone() for v in values]
        return values

    def project(self, name, values):
        if name not in self.enabled:
            return self.observe(name, values)
        # New diagnostics can fit distinct maps on each side of GELU. Retain
        # the historical shared hidden-map fallback for existing experiments.
        map_name = (
            name if name.replace("/", "_") in self.maps else name.replace("posthidden", "hidden")
        )
        mapping = self.maps[map_name.replace("/", "_")]
        projected = mapping.project(*values)
        if not self.record_statistics:
            return self.observe(name, projected)
        for source, (before, after) in enumerate(zip(values, projected)):
            x, error = before.double(), (after - before).double()
            record = self.statistics.setdefault(f"{name}/source{source}", [0.0, 0.0, 0.0, 0.0])
            increments = [
                x.numel(),
                x.sum().item(),
                x.square().sum().item(),
                error.square().sum().item(),
            ]
            for i, increment in enumerate(increments):
                record[i] += increment
        return self.observe(name, projected)

    def feedforward(self, index, layers, normalized):
        hidden = self.project(
            f"hidden/{index}", [layer.linear1(value) for layer, value in zip(layers, normalized)]
        )
        hidden = self.project(
            f"posthidden/{index}", [layer.activation(value) for layer, value in zip(layers, hidden)]
        )
        return [layer.linear2(h) for layer, h in zip(layers, hidden)]

    def finish_block(self, index, middle, updates):
        return self.project(f"residual/{index+1}", [x + y for x, y in zip(middle, updates)])

    def forward(self, graph):
        x = graph.x
        if self.use_k_hot:
            x = torch.cat((self.khot_embedding_tensor[x[:, :5].argmax(-1)], x[:, -5:]), -1)
        counts = scatter_add(
            torch.ones_like(graph.pos[:, :1]), graph.batch, dim_size=graph.batch.max().item() + 1
        )
        centers = scatter_add(graph.pos, graph.batch, dim_size=len(counts)) / counts
        pos = graph.pos - centers[graph.batch]
        lifted = lift(x, None, self.group)
        embedding = self.project("embedding", [embed(lifted) for embed in self.embedders])
        position = self.project("position", [ape(pos) for ape in self.apes])
        values = self.project("residual/0", [x + p for x, p in zip(embedding, position)])
        for i, layers in enumerate(zip(*self.tails)):
            normalized = [
                layer.norm1(value.unflatten(-1, (self.group.G, -1))).flatten(-2)
                for layer, value in zip(layers, values)
            ]
            normalized = self.project(f"norm1/{i}", normalized)
            attention = [
                layer.interaction(value, pos, batch=graph.batch, avg_num_nodes=self.avg_num_nodes)
                for layer, value in zip(layers, normalized)
            ]
            self.observe(f"attention/{i}", attention)
            middle = self.project(
                f"middle/{i}", [value + attn for value, attn in zip(values, attention)]
            )
            normalized = [
                layer.norm2(value.unflatten(-1, (self.group.G, -1))).flatten(-2)
                for layer, value in zip(layers, middle)
            ]
            normalized = self.project(f"norm2/{i}", normalized)
            values = self.finish_block(i, middle, self.feedforward(i, layers, normalized))
        outputs = []
        for task, (value, head) in enumerate(zip(values, self.heads)):
            value = pool(value, graph.batch, None, self.avg_num_nodes, False, self.mean_aggregation)
            scalar = to_scalars_vectors(head(value), 1, 0, self.group)[0].squeeze(-1)
            outputs.append(scalar * self.scales[task] + self.shifts[task])
        return torch.stack(outputs, -1)


class WrappedNorm(nn.Module):
    """M_norm (LN_A(U_input z), LN_B(U_input z)); source affine terms stay intact."""

    def __init__(self, sources, input_map, output_map):
        super().__init__()
        self.sources = nn.ModuleList(copy.deepcopy(sources))
        self.input_map, self.output_map = input_map, output_map

    def forward(self, x):
        values = [
            norm(value.unflatten(-1, (self.input_map.G, self.input_map.source_fields))).flatten(-2)
            for norm, value in zip(self.sources, self.input_map.unmerge(x))
        ]
        return self.output_map.merge(*values)


class WrappedAPE(nn.Module):
    def __init__(self, sources, output_map):
        super().__init__()
        self.sources = nn.ModuleList(copy.deepcopy(sources))
        self.output_map = output_map

    def forward(self, pos):
        return self.output_map.merge(*(source(pos) for source in self.sources))


class WrappedBlock(nn.Module):
    """Explicit nonlinear graph wrapping; only affine operations are absorbed."""

    def __init__(self, sources, maps, index, solid, initialize=True):
        super().__init__()
        left, right = sources
        for layer in sources:
            if layer.swiglu or layer.gamma_1 is not None or layer.gamma_2 is not None:
                raise ValueError("Requires the pilot GELU FFN without LayerScale")
        self.input_map = maps[f"residual/{index}"]
        self.middle_map = maps[f"middle/{index}"]
        self.output_map = maps[f"residual/{index+1}"]
        self.identity_skip1 = self.input_map.clusters == self.middle_map.clusters
        self.identity_skip2 = self.middle_map.clusters == self.output_map.clusters
        norm1_map, norm2_map = maps[f"norm1/{index}"], maps[f"norm2/{index}"]
        hidden_map = maps[f"hidden/{index}"]
        self.norm1 = WrappedNorm([left.norm1, right.norm1], self.input_map, norm1_map)
        self.norm2 = WrappedNorm([left.norm2, right.norm2], self.middle_map, norm2_map)
        self.attentions = nn.ModuleList([copy.deepcopy(layer.interaction) for layer in sources])
        self.linear1 = absorb_linear(
            left.linear1, right.linear1, norm2_map, hidden_map, solid, initialize
        )
        self.linear2 = absorb_linear(
            left.linear2, right.linear2, hidden_map, self.output_map, solid, initialize
        )
        self.activation = left.activation

    def forward(self, x, pos, batch, avg_num_nodes):
        normalized = self.norm1(x)
        inputs = self.norm1.output_map.unmerge(normalized)
        attention = self.middle_map.merge(
            *[
                layer(value, pos, batch=batch, avg_num_nodes=avg_num_nodes)
                for layer, value in zip(self.attentions, inputs)
            ]
        )
        # Different residual maps require the actual wrapped skip M_out U_in.
        skip = x if self.identity_skip1 else self.middle_map.merge(*self.input_map.unmerge(x))
        middle = skip + attention
        ff = self.linear2(self.activation(self.linear1(self.norm2(middle))))
        skip = (
            middle
            if self.identity_skip2
            else self.output_map.merge(*self.middle_map.unmerge(middle))
        )
        return skip + ff


class GraphZipitModel(MultiTaskModel):
    """Node-wise M f^oplus U graph with source attention/norm/positional operations."""

    def __init__(self, sources, specifications, shared_blocks, initialize=True):
        super().__init__(sources, sources[0], shared_blocks)
        self.specifications = copy.deepcopy(specifications)
        if not shared_blocks:
            return
        group, solid = self.group, sources[0].config.model.solid_name
        maps = {
            name: FieldMap(group, spec["source_fields"], spec["clusters"])
            for name, spec in specifications.items()
        }
        initial = maps["residual/0"]
        channels = sources[0].net.x_embedder.in_channels
        identity = int((group.cayley_table == torch.arange(group.G)[None, :]).all(1).nonzero()[0])
        duplicated_input = FieldMap(
            group, channels, [{i: identity, channels + i: identity} for i in range(channels)]
        )
        self.shared_embedder = absorb_linear(
            *(model.net.x_embedder for model in sources),
            duplicated_input,
            initial,
            solid,
            initialize,
        )
        self.shared_ape = WrappedAPE([model.net.ape for model in sources], initial)
        self.shared_layers = nn.ModuleList(
            [
                WrappedBlock([model.net.layers[i] for model in sources], maps, i, solid, initialize)
                for i in range(shared_blocks)
            ]
        )
        self.boundary_map = maps[f"residual/{shared_blocks}"]

    def split_common(self, common):
        return self.boundary_map.unmerge(common) if self.shared_blocks else (None, None)


def save_bundle(model, path, metadata):
    if getattr(model, "bundle_format", None) == "platonic-qm9-single-ffn-v1":
        torch.save(
            {
                "format": model.bundle_format,
                "configs": model.configs,
                "copies": model.output_copies,
                "hidden_fields": model.shared_ffn.hidden_fields,
                "state_dict": model.state_dict(),
                "metadata": metadata,
            },
            path,
        )
        return
    torch.save(
        {
            "format": (
                "platonic-qm9-wrapped-graph-v1"
                if isinstance(model, GraphZipitModel)
                else "platonic-qm9-shared-prefix-v1"
            ),
            "configs": model.configs,
            "shared_blocks": model.shared_blocks,
            "state_dict": model.state_dict(),
            "metadata": metadata,
            "maps": model.specifications if isinstance(model, GraphZipitModel) else None,
        },
        path,
    )


def load_bundle(path):
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if bundle["format"] not in (
        "platonic-qm9-shared-prefix-v1",
        "platonic-qm9-wrapped-graph-v1",
        "platonic-qm9-single-ffn-v1",
    ):
        raise ValueError("Unknown bundle format")
    sources = [qm9.QM9Model(config).eval() for config in bundle["configs"]]
    if bundle["format"] == "platonic-qm9-single-ffn-v1":
        from shared_ffn import SharedFFNModel

        model = SharedFFNModel(sources, bundle["copies"], bundle["hidden_fields"])
    elif bundle["format"] == "platonic-qm9-wrapped-graph-v1":
        model = GraphZipitModel(sources, bundle["maps"], bundle["shared_blocks"], initialize=False)
    else:
        model = MultiTaskModel(sources, sources[0], bundle["shared_blocks"])
    model.load_state_dict(bundle["state_dict"], strict=True)
    return model.eval()
