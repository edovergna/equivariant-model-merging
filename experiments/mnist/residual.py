"""C4 residual-CNN sources for grayscale datasets and CIFAR-10; never submits jobs."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from escnn import gspaces, nn as enn

from common.engine import classification_optimizer, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.mnist.data import augmentation_for_group
from experiments.mnist.disjoint_tasks import TASKS, evaluate_task, task_datasets, train_endpoints
from experiments.mnist.models import count_parameters
from experiments.mnist.run import checkpoint_sha256, make_loader, symmetry_actions, validate_config
from third_party.escnn.residual_block import WideBasic, convolution

ROOT = Path(__file__).resolve().parents[2]


class ResidualCNN(nn.Module):
    """Six author-style preactivation blocks; regular fields throughout."""

    def __init__(self, fields=(6, 12, 24), blocks_per_stage=(2, 2, 2), num_classes=5,
                 input_channels=1, input_size=29):
        super().__init__()
        self.gspace = gspaces.rot2dOnR2(N=4)
        self.in_type = enn.FieldType(self.gspace, [self.gspace.trivial_repr] * input_channels)
        types = [enn.FieldType(self.gspace, [self.gspace.regular_repr] * f) for f in fields]
        self.fields, self.blocks_per_stage = tuple(fields), tuple(blocks_per_stage)
        self.input_size = input_size
        self.mask = enn.MaskModule(self.in_type, input_size, margin=1)
        self.stem = convolution(self.in_type, types[0], 5)
        blocks, previous, self.stage_ends = [], types[0], []
        self.block_stages = []
        for stage, (out_type, count) in enumerate(zip(types, blocks_per_stage)):
            for index in range(count):
                stride = 2 if stage > 0 and index == 0 else 1
                blocks.append(WideBasic(previous, out_type, out_type, stride))
                self.block_stages.append(stage)
                previous = out_type
            self.stage_ends.append(len(blocks) - 1)
        self.blocks = nn.ModuleList(blocks)
        self.final_bn = enn.InnerBatchNorm(previous, momentum=0.1)
        self.final_relu = enn.ReLU(previous, inplace=False)
        self.head = nn.Linear(fields[-1], num_classes)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, images):
        value = self.stem(self.mask(enn.GeometricTensor(images, self.in_type)))
        for block in self.blocks:
            value = block(value)
        return self.final_relu(self.final_bn(value))

    def forward(self, images):
        value = self.forward_features(images).tensor
        # Average over group coordinates and spatial sites; retain field identity.
        pooled = value.reshape(len(value), self.fields[-1], 4, *value.shape[2:]).mean((2, 3, 4))
        return self.head(pooled)

    def interface_plan(self):
        """Stage-tied stream maps plus independent main-branch hidden maps."""
        interfaces = [dict(name="stem", path="stem", fields=self.fields[0], stream_map="stage1")]
        for i, (block, stage) in enumerate(zip(self.blocks, self.block_stages)):
            interfaces.extend(
                [
                    dict(
                        name=f"block{i+1}/hidden",
                        path=f"blocks.{i}.relu2",
                        fields=len(block.conv1.out_type.representations),
                        stream_map=None,
                    ),
                    dict(
                        name=f"block{i+1}/output",
                        path=f"blocks.{i}",
                        fields=self.fields[stage],
                        stream_map=f"stage{stage+1}",
                    ),
                ]
            )
        return interfaces


def build_residual_model(architecture, width_scale=1.0, group="C4", family="eq"):
    if family != "eq" or group != "C4":
        raise ValueError("The prepared residual experiment is explicitly C4-equivariant")
    fields = tuple(max(1, round(f * width_scale)) for f in architecture["fields"])
    channels, size = architecture.get("input_channels", 1), architecture.get("input_size", 29)
    model = ResidualCNN(fields, architecture["blocks_per_stage"], num_classes=5,
                        input_channels=channels, input_size=size)
    model.train()
    provenance = json.loads((ROOT / "third_party/escnn/residual_provenance.json").read_text())
    return model, dict(
        name="C4 regular-field preactivation residual CNN",
        fields=list(fields),
        scalar_widths=[4 * f for f in fields],
        blocks_per_stage=architecture["blocks_per_stage"],
        identity_shortcuts=sum(b.shortcut is None for b in model.blocks),
        projection_shortcuts=sum(b.shortcut is not None for b in model.blocks),
        input_channels=channels,
        input_size=size,
        group=group,
        output_classes=5,
        readout="mean over group and space, linear task head",
        trainable_parameters=count_parameters(model),
        upstream=provenance,
        interface_plan=model.interface_plan(),
    )


def load_config(path):
    config = json.loads(path.read_text())
    if set(config) != {"training", "architecture", "merging"}:
        raise ValueError("Expected training, architecture and merging sections")
    training = config["training"]
    validate_config(training)
    architecture = config["architecture"]
    if training.get("group") != "C4" or training["models"] != ["eq"]:
        raise ValueError("Residual source setup requires the C4 equivariant family")
    if (
        not {"fields", "blocks_per_stage"} <= set(architecture)
        or set(architecture) - {"fields", "blocks_per_stage", "input_channels", "input_size"}
        or len(architecture["fields"]) != 3
        or architecture["blocks_per_stage"] != [2, 2, 2]
    ):
        raise ValueError("This controlled architecture has three two-block stages")
    if any(not isinstance(f, int) or f < 1 for f in architecture["fields"]):
        raise ValueError("Fields must be positive integers")
    expected_input = (3, 33) if training.get("dataset") == "cifar10" else (1, 29)
    if (architecture.get("input_channels", 1), architecture.get("input_size", 29)) != expected_input:
        raise ValueError(f"Dataset requires input channels/size {expected_input}")
    return config


def factory_for(config):
    return lambda family, width_scale, group: build_residual_model(
        config["architecture"], width_scale, group, family
    )


@torch.no_grad()
def check_model(config, output, root, device):
    """Native architecture/shortcut, symmetry, gradient and reload preflight."""
    torch.set_num_threads(2)
    seed_everything(610)
    model, metadata = factory_for(config)("eq", config["training"]["width_scale"], "C4")
    model = model.to(device).eval()
    images = torch.randn(3, metadata["input_channels"], metadata["input_size"],
                         metadata["input_size"], device=device)
    modules = dict(model.named_modules())
    values = {}
    handles = []
    for spec in model.interface_plan():
        handles.append(
            modules[spec["path"]].register_forward_hook(
                lambda _m, _i, value, name=spec["name"]: values.__setitem__(name, value)
            )
        )
    reference = model(images)
    features = dict(values)
    blocks = []
    for i, block in enumerate(model.blocks):
        shape = features[f"block{i+1}/output"].shape
        blocks.append(
            dict(
                index=i + 1,
                stage=model.block_stages[i] + 1,
                shape=list(shape),
                shortcut="identity" if block.shortcut is None else "projection",
            )
        )
    hidden_error, logit_error = 0.0, 0.0
    for name, action in symmetry_actions("C4"):
        actual = model(action(images))
        g = list(model.gspace.fibergroup.elements)[int(name) // 90]
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-4)
        logit_error = max(logit_error, float((actual - reference).abs().max()))
        for key, feature in features.items():
            expected = feature.transform(g).tensor
            observed = values[key].tensor
            torch.testing.assert_close(observed, expected, atol=3e-5, rtol=3e-4)
            hidden_error = max(
                hidden_error,
                float(
                    (observed - expected).square().mean().sqrt()
                    / expected.square().mean().sqrt().clamp_min(1e-12)
                ),
            )
    for handle in handles:
        handle.remove()
    # Explicitly verify the author's identity/projection branch computation.
    stream = model.stem(model.mask(enn.GeometricTensor(images, model.in_type)))
    for block in model.blocks:
        normalized = block.relu1(block.bn1(stream))
        main = block.conv2(block.relu2(block.bn2(block.conv1(normalized))))
        skip = stream if block.shortcut is None else block.shortcut(normalized)
        torch.testing.assert_close(block(stream).tensor, main.tensor + skip.tensor)
        stream = block(stream)
    model.train()
    with torch.enable_grad():
        optimizer = classification_optimizer(model, config["training"])
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(images), torch.tensor([0, 1, 2], device=device))
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise AssertionError("Nonfinite residual gradients")
        optimizer.step()
    model.eval()
    expected = model(images)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "synthetic_smoke.pt"
    save_checkpoint(checkpoint, model, dict(architecture=metadata))
    reloaded, _ = factory_for(config)("eq", config["training"]["width_scale"], "C4")
    reloaded = reloaded.to(device)
    reloaded.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"], strict=True
    )
    reloaded.eval()
    torch.testing.assert_close(reloaded(images), expected)
    for _, action in symmetry_actions("C4"):
        torch.testing.assert_close(reloaded(action(images)), expected, atol=3e-5, rtol=3e-4)
    train, val, split = task_datasets(root, config["training"])
    for task in TASKS:
        sample, label = train[task][0]
        if sample.shape != (metadata["input_channels"], metadata["input_size"], metadata["input_size"]) or not 0 <= label < 5:
            raise AssertionError("Invalid residual task data")
    result = dict(
        passed=True,
        architecture=metadata,
        blocks=blocks,
        max_logit_equivariance_error=logit_error,
        max_hidden_relative_rms=hidden_error,
        strict_reload_passed=True,
        synthetic_optimizer_step=True,
        source_training_performed=False,
        test_evaluated=False,
        train_counts={k: len(v) for k, v in train.items()},
        validation_counts={k: len(v) for k, v in val.items()},
        split_seed=config["training"]["split_seed"],
        config=config,
        implementation_sha256={
            str(p.relative_to(ROOT)): checkpoint_sha256(p)
            for p in (Path(__file__).resolve(), ROOT / "third_party/escnn/residual_block.py")
        },
        environment=environment_info(device),
    )
    write_json(output / "checks.json", result)
    print(json.dumps(result, indent=2), flush=True)


def time_epoch(config, root, output, device):
    """Prepared timing job: one real epoch per source task; never auto-submits."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    training = config["training"]
    torch.set_num_threads(training["threads"])
    train, val, _ = task_datasets(root, training, augment=True)
    rows = []
    for i, task in enumerate(TASKS):
        seed_everything(i * 10000)
        model, architecture = factory_for(config)("eq", training["width_scale"], "C4")
        model = model.to(device)
        loader = make_loader(train[task], training, device, i * 10000 + 1, train=True)
        validation = make_loader(val[task], training, device, training["split_seed"])
        optimizer = classification_optimizer(model, training)
        started = time.monotonic()
        metrics = train_epoch(
            model,
            loader,
            optimizer,
            device,
            augmentation_for_group("C4"),
            torch.Generator().manual_seed(i * 10000 + 2),
        )
        validation_metrics = evaluate_task(model, validation, device, symmetry_actions("C4"))
        elapsed = time.monotonic() - started
        rows.append(
            dict(
                task=task,
                epoch_seconds=elapsed,
                train=metrics,
                validation=validation_metrics,
                planned_epochs=training["epochs"],
                estimated_run_hours=training["epochs"] * elapsed / 3600,
                architecture=architecture,
            )
        )
    write_json(
        output / "timing.json",
        dict(
            rows=rows,
            includes_source_initialization=False,
            estimate="one-epoch timing, not a measured full-run cost",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check", "time", "train-pilot", "train"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--replicates", type=int, nargs="+")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "prepare":
        train, val, split = task_datasets(args.data_root, config["training"], download=True)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.output_dir / "data.json", dict(
            dataset=config["training"].get("dataset", "mnist"),
            train_counts={k: len(v) for k, v in train.items()},
            validation_counts={k: len(v) for k, v in val.items()},
            split=split, test_evaluated=False))
    elif args.command == "check":
        check_model(config, args.output_dir, args.data_root, device)
    elif args.command == "time":
        time_epoch(config, args.data_root, args.output_dir, device)
    else:
        seeds = (
            [0] if args.command == "train-pilot" else args.replicates or config["training"]["seeds"]
        )
        if not set(seeds) <= set(config["training"]["seeds"]):
            parser.error("Replicates must be in the frozen config")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            training=config["training"],
            architecture=config["architecture"],
            implementation_sha256={
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (
                    Path(__file__).resolve(),
                    ROOT / "third_party/escnn/residual_block.py",
                    ROOT / "experiments/mnist/disjoint_tasks.py",
                )
            },
        )
        if config["training"].get("dataset") == "cifar10":
            manifest["implementation_sha256"].update({
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (ROOT / "common/engine.py", ROOT / "experiments/mnist/data.py")
            })
        path = args.output_dir / "residual_protocol.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Output contains a different residual architecture or source recipe")
        write_json(path, manifest)
        for task in [args.task] if args.task else TASKS:
            train_endpoints(
                config["training"],
                args.data_root,
                args.output_dir,
                device,
                "eq",
                task,
                seeds,
                model_factory=factory_for(config),
            )


if __name__ == "__main__":
    main()
