"""First residual merge: one stem and optional identity block, two retained tails.

The stream map is tied across the first block's input and residual sum. A
separate map acts inside its branch. Decode explicitly BEFORE suffix BN/ReLU.
No compression map is commuted through a nonlinearity as an exact identity.
"""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

from common.runtime import inference_flops, save_checkpoint, seed_everything, write_json
from common.zipit_reference import official
from experiments.mnist import task_study as study
from experiments.mnist.data import training_data
from experiments.mnist.finite_group import planar_group
from experiments.mnist.orbit_merging import (
    OrbitBatchNorm,
    action_orbits,
    dense_map_checks,
    fit_equivariant_decoder,
    orbit_ward,
    quotient_actions,
)
from experiments.mnist.residual import ROOT, build_residual_model, load_config
from experiments.mnist.run import checkpoint_sha256, make_loader, symmetry_actions
from experiments.mnist.zipit import ZipMap, recalibrate_batch_norm

METHODS = ("official_scalar", "equal_mean", "fit_half", "fit_full")
INTERFACES = ("stream", "hidden")


def regular_actions(width):
    group = planar_group("C4")
    return torch.stack(
        [torch.kron(torch.eye(width // 4), group.left_regular_matrix(g)) for g in range(4)]
    )


def scalar_norm(source):
    """Expand native or orbit-tied BN values to scalar vectors, without fitting."""
    if isinstance(source, nn.BatchNorm2d):
        return copy.deepcopy(source)
    if isinstance(source, OrbitBatchNorm):
        banks = [(getattr(source, f"indices_{size}"), bank) for size, bank in source.banks.items()]
        width = source.width
    else:
        bank = next(m for m in source.modules() if isinstance(m, nn.BatchNorm3d))
        width = bank.num_features * 4
        banks = [(torch.arange(width, device=bank.weight.device), bank)]
    first = banks[0][1]
    result = nn.BatchNorm2d(
        width,
        eps=first.eps,
        momentum=first.momentum,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        for indices, bank in banks:
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(result, name)[indices] = getattr(bank, name).repeat_interleave(
                    len(indices) // bank.num_features
                )
        result.num_batches_tracked.copy_(first.num_batches_tracked)
    return result


def orbit_norm(source):
    scalar = scalar_norm(source)
    return OrbitBatchNorm(action_orbits(regular_actions(scalar.num_features)), scalar)


class ChannelMap(nn.Module):
    """A fixed 1x1 linear map; it remains an actual operation in resource counts."""

    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", matrix.detach().clone())

    def forward(self, value):
        return F.conv2d(value, self.matrix[:, :, None, None])


class TensorBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.bn1, self.bn2 = orbit_norm(source.bn1), orbit_norm(source.bn2)
        self.relu1, self.relu2 = nn.ReLU(), nn.ReLU()
        self.conv1, self.conv2 = source.conv1.export(), source.conv2.export()
        self.preactivated_skip = source.shortcut is not None
        self.shortcut = source.shortcut.export() if self.preactivated_skip else nn.Identity()

    def forward(self, value):
        normalized = self.relu1(self.bn1(value))
        branch = self.conv2(self.relu2(self.bn2(self.conv1(normalized))))
        return branch + self.shortcut(normalized if self.preactivated_skip else value)


class TensorResidual(nn.Module):
    """Literal full-filter export with native regular-orbit normalization."""

    def __init__(self, source):
        super().__init__()
        source.eval()
        self.register_buffer("mask", source.mask.mask.detach().clone())
        self.stem = source.stem.export()
        self.blocks = nn.ModuleList(TensorBlock(block) for block in source.blocks)
        self.final_bn, self.final_relu = orbit_norm(source.final_bn), nn.ReLU()
        self.head = copy.deepcopy(source.head)

    def readout(self, value):
        value = self.final_relu(self.final_bn(value))
        value = value.reshape(len(value), self.head.in_features, 4, *value.shape[2:]).mean(
            (2, 3, 4)
        )
        return self.head(value)

    def forward(self, images):
        value = self.stem(images * self.mask)
        for block in self.blocks:
            value = block(value)
        return self.readout(value)


def transport_conv(sources, merge, unmerge):
    """M diag(Wa,Wb) U, also supporting a widened uncompressed control."""
    reference = sources[0]
    if any(conv.bias is not None for conv in sources):
        raise ValueError("This source architecture has bias-free convolutions")
    m, u = merge.to(reference.weight), unmerge.to(reference.weight)
    weights = sum(
        torch.einsum("ao,oihw,ib->abhw", mi, conv.weight, ui)
        for mi, conv, ui in zip(m.chunk(2, 1), sources, u.chunk(2, 0))
    )
    result = nn.Conv2d(
        u.shape[1],
        m.shape[0],
        reference.kernel_size,
        stride=reference.stride,
        padding=reference.padding,
        bias=False,
        device=weights.device,
        dtype=weights.dtype,
    )
    with torch.no_grad():
        result.weight.copy_(weights)
    return result


def transport_norm(sources, merge, actions):
    banks = [scalar_norm(source) for source in sources]
    reference = banks[0]
    result = nn.BatchNorm2d(
        len(merge),
        eps=reference.eps,
        momentum=reference.momentum,
        device=reference.weight.device,
        dtype=reference.weight.dtype,
    )
    with torch.no_grad():
        for name in ("weight", "bias", "running_mean", "running_var"):
            values = torch.cat([getattr(bank, name) for bank in banks])
            getattr(result, name).copy_(merge.to(values) @ values)
        result.num_batches_tracked.copy_(reference.num_batches_tracked)
    return result if actions is None else OrbitBatchNorm(action_orbits(actions), result)


class ResidualPrefixMerge(nn.Module):
    """One actual shared prefix; source stem/block parameters are removed from tails."""

    def __init__(self, sources, maps, blocks=1, actions=None, normalization_maps=None):
        super().__init__()
        if blocks not in (0, 1) or len(maps) != 2:
            raise ValueError("First experiment supports stem or stem plus one identity block")
        if any(source.blocks[0].preactivated_skip for source in sources):
            raise ValueError("The first shared block must have an identity source shortcut")
        self.blocks = blocks
        self.register_buffer("mask", sources[0].mask.detach().clone())
        stream, hidden = maps
        norm = maps if normalization_maps is None else normalization_maps
        self.stem = transport_conv([s.stem for s in sources], stream.merge, torch.ones(2, 1))
        if actions is not None:
            self.register_buffer("stream_actions", actions[0].detach().clone())
            self.register_buffer("hidden_actions", actions[1].detach().clone())
        self.block = nn.Identity()
        if blocks:
            block = copy.deepcopy(sources[0].blocks[0])
            block.conv1 = transport_conv(
                [s.blocks[0].conv1 for s in sources], hidden.merge, stream.unmerge
            )
            block.conv2 = transport_conv(
                [s.blocks[0].conv2 for s in sources], stream.merge, hidden.unmerge
            )
            block.bn1 = transport_norm(
                [s.blocks[0].bn1 for s in sources],
                norm[0].merge,
                None if actions is None else actions[0],
            )
            block.bn2 = transport_norm(
                [s.blocks[0].bn2 for s in sources],
                norm[1].merge,
                None if actions is None else actions[1],
            )
            # Use literal M U, including the official matcher's epsilon coefficients.
            block.shortcut = ChannelMap((stream.merge @ stream.unmerge).to(block.conv1.weight))
            block.preactivated_skip = False
            self.block = block
        self.suffixes = nn.ModuleList()
        for index, source in enumerate(sources):
            tail = copy.deepcopy(source)
            del tail.stem
            del tail.mask
            tail.blocks = tail.blocks[blocks:]
            tail.decoder = ChannelMap(stream.unmerge.chunk(2, 0)[index].to(source.stem.weight))
            self.suffixes.append(tail)

    def shared_features(self, images):
        return self.block(self.stem(images * self.mask))

    def forward(self, images, task=None):
        shared = self.shared_features(images)
        outputs = []
        for index in range(2) if task is None else [{"a": 0, "b": 1}[task]]:
            tail = self.suffixes[index]
            value = tail.decoder(shared)  # BEFORE its first preactivation BN/ReLU.
            for block in tail.blocks:
                value = block(value)
            outputs.append(tail.readout(value))
        return torch.cat(outputs, 1) if task is None else outputs[0]


@torch.inference_mode()
def collect_statistics(sources, loader, device, examples, samples_per_batch=512):
    """Natural-source post-BN/ReLU observations; identical sampling for both methods."""
    values, handles = {}, []
    width = 2 * sources[0].stem.out_channels
    records = [
        dict(
            sum=torch.zeros(width, dtype=torch.float64),
            product=torch.zeros(width, width, dtype=torch.float64),
            count=0,
        )
        for _ in INTERFACES
    ]
    for origin, source in enumerate(sources):
        source.eval()
        for index, module in enumerate((source.blocks[0].relu1, source.blocks[0].relu2)):
            handles.append(
                module.register_forward_hook(
                    lambda _m, _i, output, key=(origin, index): values.__setitem__(key, output)
                )
            )
    seen = 0
    try:
        for images, _ in loader:
            if seen == examples:
                break
            images = images[: examples - seen].to(device)
            for _, action in symmetry_actions("C4"):
                for source in sources:
                    # Only execute the source prefix needed by these hooks.
                    source.blocks[0](source.stem(action(images) * source.mask))
                for index, record in enumerate(records):
                    rows = [values[i, index].permute(0, 2, 3, 1).flatten(0, 2) for i in range(2)]
                    selected = torch.linspace(
                        0, len(rows[0]) - 1, min(len(rows[0]), samples_per_batch), device=device
                    ).long()
                    joint = torch.cat([row[selected] for row in rows], 1).double()
                    record["sum"] += joint.sum(0).cpu()
                    record["product"] += (joint.T @ joint).cpu()
                    record["count"] += len(joint)
            seen += len(images)
    finally:
        for handle in handles:
            handle.remove()
    if seen != examples:
        raise ValueError("Insufficient training calibration images")
    return records


def make_maps(records, settings):
    scalar = study.make_maps(records, "official_scalar", settings["alpha"], settings["beta"])
    equal = [orbit_ward(study.similarities(r)[0], len(r["sum"]) // 2) for r in records]
    actions = [quotient_actions(mapping.unmerge, "C4") for mapping in equal]
    variants = dict(official_scalar=scalar, equal_mean=equal)
    for name, strength in (("fit_half", 0.5), ("fit_full", 1.0)):
        variants[name] = [
            fit_equivariant_decoder(r, m, "C4", strength, settings["relative_ridge"])
            for r, m in zip(records, equal)
        ]
    for method, maps in variants.items():
        if method != "official_scalar":
            for mapping, action in zip(maps, actions):
                dense_map_checks(mapping.merge, mapping.unmerge, action, "C4")
    return variants, actions


def control_maps(width, uncompressed=False):
    if uncompressed:
        m, u = torch.eye(2 * width), torch.eye(2 * width)
    else:
        u = torch.eye(width).repeat(2, 1)
        m = u.T / 2
    return [ZipMap(m.clone(), u.clone(), {}) for _ in INTERFACES]


@torch.inference_mode()
def structural_checks(native, sources, images):
    result = {}
    for index, (source, exported) in enumerate(zip(native, sources)):
        error = 0.0
        for _, action in symmetry_actions("C4"):
            actual, expected = exported(action(images)), source(action(images))
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
            error = max(error, float((actual - expected).abs().max()))
        result[f"source_{index}_export_max_logit_error"] = error
    for blocks in (0, 1):
        maps = control_maps(sources[0].stem.out_channels, True)
        actions = [quotient_actions(m.unmerge, "C4") for m in maps]
        model = ResidualPrefixMerge(sources, maps, blocks, actions).to(images.device).eval()
        for _, action in symmetry_actions("C4"):
            expected = torch.cat([s(action(images)) for s in sources], 1)
            torch.testing.assert_close(model(action(images)), expected, atol=3e-5, rtol=3e-4)
        result[f"uncompressed_{blocks}_passed"] = True
        for index, source in enumerate(sources):
            maps = control_maps(source.stem.out_channels)
            actions = [quotient_actions(m.unmerge, "C4") for m in maps]
            model = (
                ResidualPrefixMerge([source, source], maps, blocks, actions)
                .to(images.device)
                .eval()
            )
            for _, action in symmetry_actions("C4"):
                expected = source(action(images)).repeat(1, 2)
                torch.testing.assert_close(model(action(images)), expected, atol=3e-5, rtol=3e-4)
            result[f"oracle_duplicate_source_{index}_{blocks}_passed"] = True
    return result


@torch.inference_mode()
def hidden_equivariance(model, images):
    reference = model.shared_features(images)
    actions = (
        model.stream_actions
        if hasattr(model, "stream_actions")
        else regular_actions(reference.shape[1]).to(images.device)
    )
    errors = []
    for g, (_, action) in enumerate(symmetry_actions("C4")):
        expected = torch.einsum("ij,bjhw->bihw", actions[g], action(reference))
        actual = model.shared_features(action(images))
        errors.append(float((actual - expected).norm() / expected.norm().clamp_min(1e-12)))
    return dict(
        relative_rms=max(errors),
        action=(
            "assigned permutation"
            if hasattr(model, "stream_actions")
            else "canonical regular diagnostic; no guarantee"
        ),
    )


def inputs(config, source, root, device):
    training = config["training"]
    train, validation, split = training_data(root, training)
    if json.loads((source / "split_indices.json").read_text()) != split:
        raise ValueError("Residual source split differs")
    required = config["merging"]["recalibration_examples"]
    generator = torch.Generator().manual_seed(training["split_seed"] + 271828)
    labels, selections = train.dataset.targets, []
    for classes in study.TASKS.values():
        ids = [i for i in split["train"] if int(labels[i]) in classes]
        order = torch.randperm(len(ids), generator=generator)[: (required + 1) // 2]
        selections.append([ids[i] for i in order])
    indices = [i for pair in zip(*selections) for i in pair][:required]
    if len(indices) != required or set(indices) & set(split["validation"]):
        raise ValueError("Invalid or leaking calibration selection")
    cal = make_loader(Subset(train.dataset, indices), training, device, training["split_seed"])
    val = make_loader(validation, training, device, training["split_seed"])
    native, sources, records = [], [], []
    for task in ("a", "b"):
        directory = source / f"endpoints/eq/task_{task}/seed_0"
        if not (directory / "complete.json").exists():
            raise FileNotFoundError(directory)
        checkpoint = directory / "best.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["config"] != training or payload["task"] != task:
            raise ValueError("Residual source recipe or task differs")
        model, architecture = build_residual_model(config["architecture"])
        if payload["architecture"] != architecture:
            raise ValueError("Residual architecture differs")
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device).eval()
        native.append(model)
        sources.append(TensorResidual(model).to(device).eval())
        records.append(
            dict(
                task=task,
                seed=payload["model_seed"],
                epoch=payload["epoch"],
                checkpoint=str(checkpoint.resolve()),
                sha256=checkpoint_sha256(checkpoint),
            )
        )
    return native, sources, cal, val, indices, records


def run(config, source, output, root, device, check_only=False):
    if output.exists():
        raise FileExistsError(f"Choose a fresh residual merge directory: {output}")
    output.mkdir(parents=True)
    seed_everything(0)
    torch.set_num_threads(config["training"]["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    native, sources, cal, val, indices, source_records = inputs(config, source, root, device)
    images = next(iter(cal))[0][: config["merging"]["probe_examples"]].to(device)
    checks = structural_checks(native, sources, images)
    write_json(output / "checks.json", checks)
    _, provenance = official()
    write_json(
        output / "protocol.json",
        dict(
            config=config,
            sources=source_records,
            calibration_indices=indices,
            official=provenance,
            interfaces=dict(
                stream="blocks.0.relu1, tied at stem and first residual sum",
                hidden="blocks.0.relu2",
            ),
            statistics="same natural-source post-BN/ReLU samples, all C4 actions, FP64 moments; 512 spatial samples per batch/action",
            adapter="one shared stem and optional identity block; actual skip M U; explicit decoder BEFORE suffix BN/ReLU",
            fitting="frozen mixed Ward actions and BN affine initialization; raw-moment anchored regression; no labels or gradients",
            test_evaluated=False,
            check_only=check_only,
            implementation_sha256={
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (
                    Path(__file__).resolve(),
                    ROOT / "common/reconstruction.py",
                    ROOT / "experiments/mnist/orbit_merging.py",
                    ROOT / "experiments/mnist/task_study.py",
                )
            },
        ),
    )
    count = (
        min(128, config["merging"]["calibration_examples"])
        if check_only
        else config["merging"]["calibration_examples"]
    )
    statistics = collect_statistics(
        sources, cal, device, count, config["merging"]["samples_per_batch"]
    )
    torch.save(statistics, output / "activation_statistics.pt")
    variants, actions = make_maps(statistics, config["merging"])
    duplicates = study.automatic_duplicate_audit(
        statistics, config["merging"]["alpha"], [config["merging"]["beta"]]
    )
    # Greedy matching recovery is measured independently, never conflated with oracle transport.
    checks["automatic_official_duplicates"] = duplicates
    checks["automatic_official_duplicates_all_passed"] = all(
        x["recovery_passed"] for x in duplicates
    )
    write_json(output / "checks.json", checks)
    if not checks["automatic_official_duplicates_all_passed"]:
        raise AssertionError("Automatic ZipIt duplicate recovery failed; inspect checks.json")
    torch.save(
        {
            name: [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
            for name, maps in variants.items()
        },
        output / "maps.pt",
    )
    write_json(output / "actions.json", [a.tolist() for a in actions])

    def build(method, blocks):
        return ResidualPrefixMerge(
            sources,
            variants[method],
            blocks,
            None if method == "official_scalar" else actions,
            variants["equal_mean"] if method.startswith("fit_") else None,
        ).to(device)

    rows = []
    profiles = [(method, blocks) for method in METHODS for blocks in (0, 1)]
    if not check_only:
        profiles = [("unmerged", None), ("unmerged_bn_reset", None)] + profiles
    for method, blocks in profiles:
        model = (
            study.SourcePair(copy.deepcopy(sources)).to(device)
            if blocks is None
            else build(method, blocks)
        )
        if method != "unmerged":
            seen = recalibrate_batch_norm(
                model,
                cal,
                device,
                (
                    min(128, config["merging"]["recalibration_examples"])
                    if check_only
                    else config["merging"]["recalibration_examples"]
                ),
            )
        else:
            seen = 0
        model.eval()
        label = method if blocks is None else f"{method}_{'stem' if blocks == 0 else 'block1'}"
        checkpoint = output / f"{label}.pt"
        save_checkpoint(checkpoint, model, dict(method=method, shared_blocks=blocks, config=config))
        restored = (
            study.SourcePair(copy.deepcopy(sources)).to(device)
            if blocks is None
            else build(method, blocks)
        )
        restored.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"],
            strict=True,
        )
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
            if blocks is not None:
                hidden = hidden_equivariance(restored, images)
                if method != "official_scalar" and hidden["relative_rms"] > 2e-5:
                    raise AssertionError(f"Shared hidden equivariance failed: {label}: {hidden}")
            else:
                hidden = None
        if check_only:
            loader = make_loader(Subset(val.dataset, range(32)), config["training"], device, 0)
        else:
            loader = val
        metrics, predictions = study.evaluate(restored, loader, device)
        if (
            method != "official_scalar"
            and max(r["max_logit_rotation_error"] for r in metrics["tasks"].values()) > 1e-3
        ):
            raise AssertionError(f"Output invariance failed: {label}")
        if blocks is None and method == "unmerged":
            for task in ("a", "b"):
                selected = json.loads(
                    (source / f"endpoints/eq/task_{task}/seed_0/best_validation.json").read_text()
                )
                if abs(selected["accuracy"] - metrics["tasks"][task]["accuracy"]) > 1e-8:
                    raise AssertionError("Unmerged export changed selected-checkpoint accuracy")
        row = dict(
            label=label,
            method=method,
            shared_blocks=blocks,
            shared_convolutions=0 if blocks is None else 1 + 2 * blocks,
            shared_width=None if blocks is None else len(variants[method][0].merge),
            strict_reload_passed=True,
            retained_source_prefixes=(blocks is None),
            bn_reset_examples=seen,
            hidden_equivariance=hidden,
            **metrics,
            **study.resources(restored),
        )
        if not check_only:
            with torch.inference_mode():
                row["inference_flops"] = inference_flops(restored, images[:1])
            row["fixed_map_coefficients"] = sum(
                m.matrix.numel() for m in restored.modules() if isinstance(m, ChannelMap)
            )
            torch.save(predictions, output / f"{label}_predictions.pt")
        rows.append(row)
        write_json(output / "results.json", rows)
        print(
            f"{label}: A={metrics['task_a_accuracy']:.2%} B={metrics['task_b_accuracy']:.2%} mean={metrics['mean_task_accuracy']:.2%} inv={metrics['mean_invariance_error']:.2e}",
            flush=True,
        )
    checks["structural_and_execution_passed"] = True
    write_json(output / "checks.json", checks)
    lines = [
        "# First residual merge pilot",
        "",
        "Selected sources; development validation only. Both heads retained; no retraining.",
        "",
        "| Method | Shared blocks | A | B | Task mean | Joint | Invariance MSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['shared_blocks']} | {row['task_a_accuracy']:.2%} | {row['task_b_accuracy']:.2%} | {row['mean_task_accuracy']:.2%} | {row['joint_accuracy']:.2%} | {row['mean_invariance_error']:.2e} |"
        )
    lines += [
        "",
        "Zero shared blocks means one shared stem, not zero sharing. None means two full sources.",
        "Scalar uses the pinned official matcher with a new preactivation residual adapter, not the original ResNet graph.",
        "The stream map is selected at the first preactivation and tied through the sum. Dense fits keep equal-mean BN initialization.",
        "Decoders remain before suffix normalization; FLOPs include them and the actual transported skip.",
        f"Automatic official duplicate activation recovery: {checks['automatic_official_duplicates_all_passed']}; oracle gates are separate.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    write_json(
        output / "complete.json",
        dict(
            rows=len(rows),
            check_only=check_only,
            test_evaluated=False,
            automatic_official_duplicates_all_passed=checks[
                "automatic_official_duplicates_all_passed"
            ],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "merge"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(
        load_config(args.config),
        args.source_dir,
        args.output_dir,
        args.data_root,
        torch.device(args.device),
        args.command == "check",
    )


if __name__ == "__main__":
    main()
