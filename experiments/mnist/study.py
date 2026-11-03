"""Stage 1: native escnn checkpoints, exact field permutations, then averaging.

Run ``python -m experiments.mnist.study run --help``. This deliberately stops
before lossy matching, right-regular shifts, or residual architectures.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import torch
from escnn import nn as enn
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.utils.data import Subset

from common.engine import evaluate
from common.runtime import (
    environment_info,
    save_checkpoint,
    seed_everything,
    select_device,
    write_json,
)
from experiments.mnist import run
from experiments.mnist.alignment import apply_permutations, layer_specs
from experiments.mnist.data import training_data
from experiments.mnist.models import build_model, count_parameters
from experiments.mnist.zipit import collect_correlations, recalibrate_batch_norm

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/mnist/stage1_smoke.json"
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


def load_config(path):
    config = json.loads(path.read_text())
    if set(config) != {"training", "merging"}:
        raise ValueError("Expected training and merging sections")
    training, merging = config["training"], config["merging"]
    run.validate_config(training)
    if training["models"] != ["eq"] or training.get("group") != "C4" or len(training["seeds"]) != 2:
        raise ValueError("Stage 1 requires two C4 EQ seeds")
    if set(merging) != {
        "calibration_examples",
        "recalibration_examples",
        "samples_per_batch",
        "probe_examples",
    }:
        raise ValueError("Unexpected merging settings")
    if any(not isinstance(value, int) or value < 2 for value in merging.values()):
        raise ValueError("Merging sample counts must be integers >= 2")
    return config


def merge(config, root, output, device, download=False):
    training, settings = config["training"], config["merging"]
    torch.set_num_threads(training["threads"])
    seed_everything(training["split_seed"])
    destination = output / "merging"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite merge artifacts: {destination}")
    train_data, validation, split = training_data(root, training, download)
    saved_split = json.loads((output / "training/split_indices.json").read_text())
    if split != saved_split or set(split["train"]) & set(split["validation"]):
        raise ValueError("Source split mismatch or training/validation overlap")
    count = max(settings["calibration_examples"], settings["recalibration_examples"])
    if count > len(train_data):
        raise ValueError("Calibration request exceeds source training set")
    calibration_order = torch.randperm(
        len(train_data), generator=torch.Generator().manual_seed(training["split_seed"] + 3)
    ).tolist()
    calibration_data = Subset(train_data, calibration_order[:count])
    calibration_loader = run.make_loader(calibration_data, training, device, training["split_seed"])
    val_loader = run.make_loader(validation, training, device, training["split_seed"])
    images = next(iter(calibration_loader))[0][: settings["probe_examples"]].to(device)

    def build(state=None):
        model = build_model("eq", training["width_scale"], "C4")[0].to(device)
        if state is not None:
            model.load_state_dict(state, strict=True)
        return model.eval()

    paths = [output / f"training/seed_{seed}/eq/best.pt" for seed in training["seeds"]]
    for path in paths:
        if not (path.parent / "complete.json").exists():
            raise ValueError(f"Source training is incomplete: {path}")
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    if any(
        p["config"] != training or p["seed"] != seed for p, seed in zip(payloads, training["seeds"])
    ):
        raise ValueError("Source configuration differs from requested study")
    sources = [build(p["state_dict"]) for p in payloads]
    layout = representation_metadata(sources[0])
    specs, final_weight = layer_specs(sources[0], "eq")
    states = [canonical_state(model) for model in sources]
    # Gate the known legal permutation separately from data-dependent matching.
    random_permutations = [torch.randperm(spec.units) for spec in specs]
    random_state = apply_permutations(states[0], specs, final_weight, random_permutations)
    gates = {
        "known_permutation": verify_transport(
            sources[0], build(random_state), random_permutations, images
        )
    }
    identity_state = average_states(states[0], states[0], sources[0])
    if any(not torch.equal(value, states[0][key]) for key, value in identity_state.items()):
        raise AssertionError("Self averaging changed persistent state")
    with torch.inference_mode():
        torch.testing.assert_close(
            build(identity_state)(images), sources[0](images), atol=ATOL, rtol=RTOL
        )
    gates["identity_average"] = "passed (exact persistent state and matching predictions)"

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    correlations, seen = collect_correlations(
        sources,
        "eq",
        [spec.units for spec in specs],
        calibration_loader,
        device,
        settings["calibration_examples"],
        settings["samples_per_batch"],
        rotations=True,
    )
    permutations, matching = [], []
    for spec, correlation in zip(specs, correlations):
        rows, columns = linear_sum_assignment(
            correlation[: spec.units, spec.units :].numpy(), maximize=True
        )
        permutation = torch.empty(spec.units, dtype=torch.long)
        permutation[torch.as_tensor(rows)] = torch.as_tensor(columns)
        permutations.append(permutation)
        matching.append(
            dict(
                weight=spec.weight,
                permutation=permutation.tolist(),
                mean_selected_correlation=correlation[
                    torch.arange(spec.units), spec.units + permutation
                ]
                .mean()
                .item(),
            )
        )
    aligned = apply_permutations(states[1], specs, final_weight, permutations)
    plain = average_states(*states, sources[0])
    aligned_average = average_states(states[0], aligned, sources[0])
    if device.type == "cuda":
        torch.cuda.synchronize()
    merge_seconds = time.perf_counter() - start
    gates["selected_permutation"] = verify_transport(
        sources[1], build(aligned), permutations, images
    )
    gates["merge_unmerge_maps"] = verify_permutation_maps(sources[0], permutations)

    destination.mkdir(parents=True)
    source_manifest = [
        dict(path=str(path.resolve()), sha256=run.checkpoint_sha256(path), seed=seed)
        for path, seed in zip(paths, training["seeds"])
    ]
    write_json(
        destination / "protocol.json",
        dict(
            config=config,
            sources=source_manifest,
            upstream=json.loads((ROOT / "third_party/escnn/provenance.json").read_text()),
            environment=environment_info(device),
            calibration_examples=seen,
            implementation_sources={
                str(path.relative_to(ROOT)): run.checkpoint_sha256(path)
                for path in (
                    Path(__file__).resolve(),
                    ROOT / "experiments/mnist/alignment.py",
                    ROOT / "experiments/mnist/models.py",
                    ROOT / "experiments/mnist/data.py",
                    ROOT / "experiments/mnist/zipit.py",
                    ROOT / "experiments/mnist/run.py",
                    ROOT / "common/runtime.py",
                    ROOT / "common/engine.py",
                    ROOT / "third_party/escnn/tutorial_model.py",
                )
            },
            calibration_indices=[
                split["train"][i] for i in calibration_order[: settings["calibration_examples"]]
            ],
            recalibration_indices=[
                split["train"][i] for i in calibration_order[: settings["recalibration_examples"]]
            ],
            score="post-activation Pearson; flatten corresponding images, orientations and spatial positions; no orientation averaging",
            alignment="cross-source one-to-one Hungarian; no shifts, within-source compression or official ZipIt claim",
            batch_norm="raw averaged moments and separate reset controls for every baseline; all four C4 actions; cumulative batch averages",
            merge_seconds=merge_seconds,
            merge_timing="activation collection, Hungarian matching and parameter transport; excludes checks, BN reset and evaluation",
            test_evaluated=False,
            representation_metadata=layout,
        ),
    )
    write_json(destination / "matching.json", matching)
    torch.save(correlations, destination / "correlations.pt")
    write_json(destination / "checks.json", gates)
    base_states = dict(
        source_a=states[0],
        source_b=states[1],
        parameter_average=plain,
        field_aligned_average=aligned_average,
    )
    rows = []
    source_parameters = count_parameters(sources[0])
    for recalibrated in (False, True):
        policy = "training_reset" if recalibrated else "original_or_averaged"
        models = {}
        for name, state in base_states.items():
            model = build(state)
            if recalibrated:
                recalibrate_batch_norm(
                    model, calibration_loader, device, settings["recalibration_examples"]
                )
                model.eval()
            checkpoint = destination / f"{name}_{policy}.pt"
            metadata = dict(payloads[1] if name == "source_b" else payloads[0])
            metadata.pop("state_dict")
            # Do not attach source validation scores to a changed BN/merge artifact.
            # Actual reloaded-model metrics are written to results.json below.
            metadata.pop("validation", None)
            metadata.update(method=name, batch_norm_policy=policy, sources=source_manifest)
            if name not in ("source_a", "source_b"):
                # Existing evaluate/predict entry points require an integer RNG
                # seed; this is not a claim that the merge was trained with it.
                metadata["seed"] = training["split_seed"]
                metadata["seed_role"] = (
                    "inference reproducibility; source initialization seeds are in sources"
                )
                metadata["epoch"] = None
            save_checkpoint(checkpoint, model, metadata)
            reloaded = build(
                torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
            )
            with torch.inference_mode():
                before = model(images)
                torch.testing.assert_close(reloaded(images), before, atol=ATOL, rtol=RTOL)
                reloaded.train().eval()
                torch.testing.assert_close(reloaded(images), before, atol=ATOL, rtol=RTOL)
            gates[f"reload_and_cache_transition_{name}_{policy}"] = "passed"
            # Evaluate the reloaded persistent model, not an in-memory filter edit.
            models[name] = reloaded
        models["prediction_ensemble"] = (
            PredictionEnsemble([models["source_a"], models["source_b"]]).to(device).eval()
        )
        for name, model in models.items():
            metrics = evaluate(model, val_loader, device, run.symmetry_actions("C4"))
            hidden = None if name == "prediction_ensemble" else hidden_equivariance(model, images)
            row = dict(
                method=name,
                batch_norm_policy=policy,
                **metrics,
                parameters=count_parameters(model),
                parameter_fraction_of_source_pair=count_parameters(model) / (2 * source_parameters),
                backbone_fraction_shared=(
                    1.0 if name in ("parameter_average", "field_aligned_average") else 0.0
                ),
                calibration_examples=seen if name == "field_aligned_average" else 0,
                recalibration_examples=settings["recalibration_examples"] if recalibrated else 0,
                merge_seconds=merge_seconds if name == "field_aligned_average" else None,
                hidden_equivariance=hidden,
            )
            rows.append(row)
            print(f"{name} [{policy}]: validation accuracy={metrics['accuracy']:.2%}", flush=True)
    for row in rows:
        specialists = [
            r["accuracy"]
            for r in rows
            if r["batch_norm_policy"] == row["batch_norm_policy"]
            and r["method"] in ("source_a", "source_b")
        ]
        row["accuracy_change_from_source_mean_pp"] = 100 * (row["accuracy"] - sum(specialists) / 2)
    write_json(destination / "results.json", rows)
    columns = [
        "method",
        "batch_norm_policy",
        "accuracy",
        "accuracy_change_from_source_mean_pp",
        "parameters",
        "parameter_fraction_of_source_pair",
        "backbone_fraction_shared",
        "calibration_examples",
        "recalibration_examples",
        "merge_seconds",
        "invariance_error",
        "max_logit_rotation_error",
    ]
    with (destination / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Stage 1: native C4 CNN baselines",
        "",
        "Development validation only; no test evaluation. A short smoke run validates execution, not accuracy or convergence.",
        "",
        "| Method | BN policy | Accuracy | Delta to source mean (pp) | Parameters | Max hidden relative RMS |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        hidden = row["hidden_equivariance"]
        error = (
            f"{max(v['max_relative_rms'] for v in hidden['layers'].values()):.2e}"
            if hidden
            else "n/a"
        )
        report.append(
            f"| {row['method']} | {row['batch_norm_policy']} | {100 * row['accuracy']:.2f}% | {row['accuracy_change_from_source_mean_pp']:+.2f} | {row['parameters']:,} | {error} |"
        )
    report += [
        "",
        f"Activation collection, alignment and parameter transport: {merge_seconds:.3f} s.",
        "",
        "One source pair; no uncertainty estimate. Both averages are single native escnn networks with all backbone layers shared. The ensemble retains both models. Alignment is a conservative permutation baseline, not lossy ZipIt. Known/selected permutation, self-average, intertwiner, expanded-filter transport and strict reload/cache-transition checks passed. See protocol.json and checks.json for scope and tolerances.",
        "",
    ]
    (destination / "report.md").write_text("\n".join(report))
    write_json(destination / "checks.json", gates)
    write_json(
        destination / "complete.json", dict(rows=len(rows), checks="passed", test_evaluated=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "merge", "run"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage1/smoke")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    if args.command in ("train", "run"):
        run.train(
            config["training"],
            args.data_root,
            args.output_dir / "training",
            device,
            args.download,
            make_plots=False,
        )
    if args.command in ("merge", "run"):
        merge(config, args.data_root, args.output_dir, device, args.download)


if __name__ == "__main__":
    main()
