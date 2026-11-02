#!/usr/bin/env python3
"""QM9 commands: merge, evaluate, check, and benchmark."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import yaml
from matching import (
    matching_tables,
    construct,
    aligned_source,
    collect_graph,
    graph_maps,
    oracle_graph_maps,
    single_pair_candidates,
    single_pair_spec,
    correlations,
    zip_clusters,
)
from coordinate_maps import FieldMap, AffineFieldProjection, random_model_coordinates
from multitask_model import MultiTaskModel, GraphZipitModel, ProjectionDiagnosticModel, load_bundle
from runtime import (
    ROOT,
    TASKS,
    PAIRS,
    predict,
    symmetry,
    load_sources,
    prepare_data,
    save_checked,
    file_hash,
    latency,
)


def run_merge(args):
    graph_wrapped = getattr(args, "graph_wrapped", False)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    models, records, checkpoints, splits = load_sources()
    train = splits["train"][: args.calibration_examples]
    validation_indices = splits["val"][: args.validation_examples or None]
    assert len(train) > 0 and not np.intersect1d(train, validation_indices).size
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation_indices)
    data = prepare_data(models["alpha"], validation_indices, train)
    dataset, calibration, validation, probe = (
        data.dataset,
        data.calibration,
        data.validation,
        data.probe,
    )
    report = {
        "protocol": {
            "tasks": TASKS,
            "pairs": PAIRS,
            "seed": 0,
            "checkpoints": checkpoints,
            "checkpoint_sha256": {
                task: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for task, path in checkpoints.items()
            },
            "code_sha256": {
                name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                for name in (
                    "run.py",
                    "runtime.py",
                    "multitask_model.py",
                    "matching.py",
                    "coordinate_maps.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation_indices),
            "test_evaluated": False,
            "target_labels_used_for_matching_or_fitting": False,
            "parameter_fitting": False,
            "methods": [
                "direct_average",
                "phaseblind_zipit",
                "groupaware_zipit",
                "groupaware_matched_average",
            ],
            "shared_depths": args.shared_depths,
            "zipit_alpha": 0.3,
            "zipit_beta": 1.0,
            "zipit_scope": "FFN hidden fields clustered; residual/APE/LayerNorm/attention coordinates use jointly compatible restricted alignment followed by parameter averaging",
            "task_specific": "unshared suffix blocks, full scalar readout, shift and scale",
            "parameter_accounting": "active shared-prefix module versus independent two-head module; unused vector readouts excluded in both",
            "selection": "All predeclared variants reported; exploratory validation only, no selected test result",
            "learned_interface_fitting": False,
            "output_projection_refitting": False,
        },
        "specialists": {},
        "pairs": {},
    }
    report["protocol"]["construction"] = (
        "wrapped_graph" if graph_wrapped else "aligned_native_average"
    )
    if graph_wrapped:
        report["protocol"]["methods"] = ["phaseblind", "groupaware"]
        report["protocol"][
            "zipit_scope"
        ] = "Node-wise M f^oplus U at embeddings, APE, both normalizations, whole source attention operations, FFN linear/activation nodes, and residual additions. Affine maps absorbed exactly. No source frequencies or normalization/attention parameters averaged."
        report["protocol"][
            "residual_constraint"
        ] = "One common residual field map across all identity skips; M U = I. Task tails/heads receive source coordinates via the boundary unmerge."
        report["protocol"]["controls"] = [
            "independent specialists",
            "full-depth lossless concatenation",
        ]
        report["protocol"][
            "cost_measurement"
        ] = "Actual active parameters, saved checkpoint bytes, and measured two-task batch latency; both source attention/normalization branches are retained."
    source_predictions, all_predictions = {}, {}
    for task_index, task in enumerate(TASKS):
        pred, truth = predict(models[task], validation, args.device, specialist=True)
        source_predictions[task] = pred
        mae = float((pred - truth[:, task_index]).abs().mean())
        if not args.validation_examples and abs(mae - records[task]["best_validation_mae"]) > 1e-4:
            raise RuntimeError(f"Specialist validation does not reproduce: {task}")
        train_mean = float(dataset._data.y[splits["train"], task_index].double().mean())
        report["specialists"][task] = {
            "mae": mae,
            "training_record_mae": records[task]["best_validation_mae"],
            "constant_training_mean_mae": float((truth[:, task_index] - train_mean).abs().mean()),
            "shift": float(models[task].shift),
            "scale": float(models[task].scale),
            "original_checkpoint_parameters": sum(p.numel() for p in models[task].parameters()),
        }
        all_predictions[f"specialist_{task}"] = pred.numpy()
        print("specialist", task, report["specialists"][task], flush=True)
    all_predictions["targets_alpha_mu_gap"] = truth.numpy()
    for first, second in PAIRS:
        pair = f"{first}_{second}"
        a, b = models[first], models[second]
        pair_columns = [TASKS.index(first), TASKS.index(second)]
        pair_truth = truth[:, pair_columns]
        pair_reference = torch.stack((source_predictions[first], source_predictions[second]), -1)
        pair_report = {"tasks": [first, second], "matching": {}, "variants": {}}
        report["pairs"][pair] = pair_report
        baseline = MultiTaskModel([a, b], a, 0).eval()
        baseline_count = sum(p.numel() for p in baseline.parameters())
        baseline_latency = None

        def evaluate(name, model):
            nonlocal baseline_latency
            original_backbone = name.startswith("original_")
            pred, _ = predict(model, validation, args.device)
            checks = symmetry(model, probe, args.device)
            if checks["max_absolute_error"] > 1e-3:
                raise RuntimeError(f"Finite-group failure: {pair}/{name}")
            count = sum(p.numel() for p in model.parameters())
            metric = {
                "shared_blocks": None if original_backbone else model.shared_blocks,
                "active_parameters": count,
                "parameter_fraction_of_two_specialists": count / baseline_count,
                "encoder_block_evaluations_for_both_tasks": 2 * len(a.net.layers)
                - model.shared_blocks,
                "symmetry": checks,
                "tasks": {},
            }
            if graph_wrapped:
                metric.pop("encoder_block_evaluations_for_both_tasks")
                metric["source_attention_evaluations_for_both_tasks"] = (
                    len(a.net.layers) if original_backbone else 2 * len(a.net.layers)
                )
                metric["ffn_evaluations_for_both_tasks"] = (
                    len(a.net.layers)
                    if original_backbone
                    else 2 * len(a.net.layers) - model.shared_blocks
                )
                metric["latency"] = latency(model, validation[0], args.device)
                if baseline_latency is None:
                    baseline_latency = metric["latency"]["milliseconds_per_two_task_batch"]
                metric["latency"]["fraction_of_independent_pair"] = (
                    metric["latency"]["milliseconds_per_two_task_batch"] / baseline_latency
                )
            ratios = []
            for column, task in enumerate((first, second)):
                mae = float((pred[:, column] - pair_truth[:, column]).abs().mean())
                ratio = mae / report["specialists"][task]["mae"]
                metric["tasks"][task] = {
                    "mae": mae,
                    "mae_ratio_to_specialist": ratio,
                    "mae_divided_by_training_scale": mae / float(models[task].scale),
                }
                ratios.append(ratio)
            metric["mean_mae_ratio_to_specialists"] = float(np.mean(ratios))
            if model.shared_blocks == 0 or name == "concatenation_control":
                torch.testing.assert_close(pred, pair_reference, atol=1e-4, rtol=1e-6)
                metric["independent_specialist_max_prediction_error"] = float(
                    (pred - pair_reference).abs().max()
                )
            if original_backbone:
                task = name[len("original_") :]
                column = (first, second).index(task)
                torch.testing.assert_close(
                    pred[:, column], pair_reference[:, column], atol=1e-4, rtol=1e-6
                )
                metric["source_backbone"] = task
            path = args.output_dir / f"{pair}__{name}.pt"
            metric["reload_max_prediction_error"] = save_checked(
                model,
                path,
                {"pair": pair, "variant": name, "protocol": report["protocol"]},
                probe,
                args.device,
            )
            metric["checkpoint_bytes"] = path.stat().st_size
            pair_report["variants"][name] = metric
            all_predictions[f"{pair}__{name}"] = pred.numpy()
            (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            print(pair, name, metric, flush=True)

        evaluate("independent", baseline)
        if graph_wrapped:
            for task, source in ((first, a), (second, b)):
                evaluate(
                    f"original_{task}", MultiTaskModel([a, b], source, len(a.net.layers)).eval()
                )
            features = collect_graph([a, b], calibration, args.device)
            specs, details = graph_maps(features, a.net.group, "concatenation", args.device)
            pair_report["matching"]["concatenation_control"] = details
            evaluate(
                "concatenation_control", GraphZipitModel([a, b], specs, len(a.net.layers)).eval()
            )
            for mode in report["protocol"]["methods"]:
                specs, details = graph_maps(features, a.net.group, mode, args.device)
                pair_report["matching"][mode] = {"nodes": specs, "diagnostics": details}
                for depth in args.shared_depths:
                    evaluate(
                        f"graph_{mode}_shared{depth}", GraphZipitModel([a, b], specs, depth).eval()
                    )
            del features
            continue
        tables = matching_tables(a, b, calibration, args.device)
        for method in report["protocol"]["methods"]:
            aligned, common, metadata = construct(a, b, tables, method, args.device, probe)
            pair_report["matching"][method] = metadata
            depths = (
                [len(a.net.layers)]
                if method == "groupaware_matched_average"
                else args.shared_depths
            )
            for depth in depths:
                evaluate(
                    f"{method}_shared{depth}", MultiTaskModel([a, aligned], common, depth).eval()
                )
        del tables
    np.savez_compressed(args.output_dir / "predictions.npz", **all_predictions)
    report["elapsed_seconds"] = time.perf_counter() - start
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# QM9 property-pair merging",
        "",
        "Each task retains its own readout and normalization; no fitted interfaces or output reconstruction.",
        "",
        "| Pair | Variant | First task MAE | Second task MAE | Mean MAE / specialist MAE | Active parameter fraction |",
        "|---|---|---:|---:|---:|---:|",
    ]
    if graph_wrapped:
        lines[0] = "# Full graph-wrapped QM9 ZipIt depth sweep"
        lines[2] = (
            "No parameter-averaging shortcuts: source attention, normalization, and positional operations retained. Linear absorption is exact relative to the wrapped graph, not a guarantee of source accuracy after compression."
        )
    for pair, info in report["pairs"].items():
        for name, metric in info["variants"].items():
            first, second = info["tasks"]
            lines.append(
                f"| {pair} | {name} | {metric['tasks'][first]['mae']:.6f} | {metric['tasks'][second]['mae']:.6f} | {metric['mean_mae_ratio_to_specialists']:.3f} | {metric['parameter_fraction_of_two_specialists']:.3f} |"
            )
    if graph_wrapped:
        lines += [
            "",
            "## Measured cost for predicting both properties",
            "",
            "| Pair | Variant | Parameters | Checkpoint bytes | Batch latency (ms) | Latency / independent pair |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for pair, info in report["pairs"].items():
            for name, metric in info["variants"].items():
                measured = metric["latency"]
                lines.append(
                    f"| {pair} | {name} | {metric['active_parameters']} | {metric['checkpoint_bytes']} | {measured['milliseconds_per_two_task_batch']:.3f} | {measured['fraction_of_independent_pair']:.3f} |"
                )
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_evaluate(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not (args.parent_run / "complete.json").is_file():
        raise ValueError("Expected completed parent merge experiment")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    parent = json.loads((args.parent_run / "summary.json").read_text())
    for task, path in parent["protocol"]["checkpoints"].items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise ValueError(f"Endpoint checksum changed: {task}")
    models, _, _, _ = load_sources(parent["protocol"]["checkpoints"])
    with np.load(args.parent_run / "indices.npz") as data:
        indices = data["validation"].copy()
    np.savez(args.output_dir / "indices.npz", validation=indices)
    with np.load(args.parent_run / "predictions.npz") as data:
        truth = torch.from_numpy(data["targets_alpha_mu_gap"].copy())
        specialist = {task: torch.from_numpy(data[f"specialist_{task}"].copy()) for task in TASKS}
    assert len(indices) == len(truth)
    data = prepare_data(models["alpha"], indices)
    loader, probe = data.validation, data.probe
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "validation_examples": len(indices),
            "test_evaluated": False,
            "training_or_calibration": False,
            "interpretation": "Each original backbone evaluated with both existing frozen task heads. Off-diagonal entries are head-transfer controls, not a task the original single-head model was trained to predict.",
            "coordinate_control": "Task heads and B backbone transported together using the parent method exact alignment; own-task predictions checked against saved specialists.",
            "normalization": "Each target keeps its original shift and scale. No physical outputs from different properties are averaged.",
            "partial_zipping": "Shared embedding/APE plus 1, 2, or 4 encoder blocks; separate remaining blocks and full scalar heads.",
            "literal_scalar_reuse": "Additional numerical diagnostic only: unchanged physical scalar from a specialist compared with another property. Units and target meanings differ; this is not task-native predictive accuracy.",
        },
        "native_specialists": parent["specialists"],
        "literal_scalar_reuse_mae": {},
        "pairs": {},
    }
    for source in TASKS:
        report["literal_scalar_reuse_mae"][source] = {
            target: float((specialist[source] - truth[:, TASKS.index(target)]).abs().mean())
            for target in TASKS
        }
    arrays = {"targets_alpha_mu_gap": truth.numpy()}
    wrapped_parent = parent["protocol"].get("construction") == "wrapped_graph"
    methods = (
        ("source_heads",)
        if wrapped_parent
        else ("groupaware_zipit", "phaseblind_zipit", "direct_average")
    )
    for pair, previous in parent["pairs"].items():
        first, second = previous["tasks"]
        a, b = models[first], models[second]
        target = truth[:, [TASKS.index(first), TASKS.index(second)]]
        info = {
            "tasks": [first, second],
            "original_backbone_controls": {},
            "merged_variants": previous["variants"],
        }
        report["pairs"][pair] = info
        for method in methods:
            metadata = (
                None
                if method in ("direct_average", "source_heads")
                else previous["matching"][method]
            )
            aligned = aligned_source(b, metadata)
            for source_task, backbone in ((first, a), (second, aligned)):
                model = MultiTaskModel([a, aligned], backbone, len(a.net.layers)).eval()
                name = f"{method}__backbone_{source_task}"
                pred, observed = predict(model, loader, args.device)
                torch.testing.assert_close(observed, truth, atol=0, rtol=0)
                diagonal = previous["tasks"].index(source_task)
                torch.testing.assert_close(
                    pred[:, diagonal], specialist[source_task], atol=1e-4, rtol=1e-6
                )
                check = symmetry(model, probe, args.device)
                if check["max_absolute_error"] > 1e-3:
                    raise RuntimeError(f"Symmetry failure: {pair}/{name}")
                metrics = {
                    "source_backbone": source_task,
                    "head_coordinates": method,
                    "active_parameters": sum(p.numel() for p in model.parameters()),
                    "own_task_max_error_vs_original": float(
                        (pred[:, diagonal] - specialist[source_task]).abs().max()
                    ),
                    "symmetry": check,
                    "tasks": {},
                }
                for column, task in enumerate((first, second)):
                    x, y = pred[:, column].double(), target[:, column].double()
                    metrics["tasks"][task] = {
                        "mae": float((x - y).abs().mean()),
                        "correlation": float(np.corrcoef(x.numpy(), y.numpy())[0, 1]),
                        "own_task": task == source_task,
                    }
                path = args.output_dir / f"{pair}__{name}.pt"
                metrics["reload_max_prediction_error"] = save_checked(
                    model,
                    path,
                    {"control": name, "protocol": report["protocol"]},
                    probe,
                    args.device,
                )
                info["original_backbone_controls"][name] = metrics
                arrays[f"{pair}__{name}"] = pred.numpy()
                (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
                print(pair, name, metrics, flush=True)
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    report["elapsed_seconds"] = time.perf_counter() - start
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Original-backbone and merged-model evaluation on both properties",
        "",
        "MAE is reported separately in each target property's native units; lower is better.",
        "Original-backbone rows use both existing frozen heads. Their off-diagonal scores measure head transfer, not an originally trained second task.",
        "Each merge uses the same two heads in its matching coordinate system. No fitting or calibration is performed.",
        "",
    ]
    for pair, info in report["pairs"].items():
        first, second = info["tasks"]
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"| Model / head coordinates | {first} MAE | {second} MAE | Shared blocks | Active parameters |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method in methods:
            for task in (first, second):
                control = info["original_backbone_controls"][f"{method}__backbone_{task}"]
                lines.append(
                    f"| Original {task} backbone + both frozen heads / {method} | {control['tasks'][first]['mae']:.6f} | {control['tasks'][second]['mae']:.6f} | Single original backbone | {control['active_parameters']} |"
                )
            for name, metric in info["merged_variants"].items():
                if name.startswith(method + "_shared") or (
                    wrapped_parent and not name.startswith("original_") and name != "independent"
                ):
                    lines.append(
                        f"| {name} | {metric['tasks'][first]['mae']:.6f} | {metric['tasks'][second]['mae']:.6f} | {metric['shared_blocks']} / 4 | {metric['active_parameters']} |"
                    )
        name = "groupaware_matched_average_shared4"
        if name in info["merged_variants"]:
            metric = info["merged_variants"][name]
            lines.append(
                f"| {name} (group-aware head coordinates) | {metric['tasks'][first]['mae']:.6f} | {metric['tasks'][second]['mae']:.6f} | 4 / 4 | {metric['active_parameters']} |"
            )
        baseline = info["merged_variants"]["independent"]
        lines.append(
            f"| Two independent specialists | {baseline['tasks'][first]['mae']:.6f} | {baseline['tasks'][second]['mae']:.6f} | 0 / 4 | {baseline['active_parameters']} |"
        )
        lines.append("")
    lines.extend(
        [
            "## Literal reuse of each original scalar output",
            "",
            "These off-diagonal numbers compare different physical quantities directly. They are included for transparency, not as a meaningful multitask baseline.",
            "",
            "| Original single-head model | alpha MAE | mu MAE | gap MAE |",
            "|---|---:|---:|---:|",
        ]
    )
    for task, metrics in report["literal_scalar_reuse_mae"].items():
        lines.append(
            f"| {task} | {metrics['alpha']:.6f} | {metrics['mu']:.6f} | {metrics['gap']:.6f} |"
        )
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_pair_probe(args):
    """Reduce a single interface by one regular field, without other changes."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if min(args.calibration_examples, args.validation_examples, args.top_k) < 1:
        raise ValueError("Example counts and top-k must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, _, checkpoints, splits = load_sources()
    train, validation = (
        splits["train"][: args.calibration_examples],
        splits["val"][: args.validation_examples],
    )
    assert not np.intersect1d(train, validation).size
    data = prepare_data(models["alpha"], validation, train)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    report = {
        "protocol": {
            "checkpoints": checkpoints,
            "checkpoint_sha256": {task: file_hash(path) for task, path in checkpoints.items()},
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("run.py", "matching.py", "multitask_model.py", "coordinate_maps.py")
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "nodes": args.nodes,
            "top_k_cross_correlations": args.top_k,
            "selection": "Training-only top-k cross-source correlations, minimum balanced relative reconstruction MSE across sources, and maximum within-source correlation in each source; duplicate pairs combined. Every selected intervention reported.",
            "operation": "Exactly one projection at one interface, 32 -> 31 residual fields; every other field and network operation retained. Diagnostic uses both source networks and makes no parameter/runtime saving claim.",
            "modes": args.modes,
            "upstream_check": "Repeated uncompressed probe measures GPU numerical noise. Upstream activations must agree within atol=1e-4/rtol=1e-5 and relative RMS <= max(1e-6, 5 times measured repeat noise).",
            "correction": "raw=UM; both=T^-1 U M T with training-only per-field means and standard deviations shared over group coordinates. Identical candidates/phases across modes; no label fitting.",
            "fitting": False,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# Single-field-pair compression",
        "",
        f"{len(train)} training calibration molecules; {len(validation)} validation molecules. No fitting or test evaluation.",
        "",
        "One pair is averaged (optionally after training-only mean/scale correction) and copied back at one interface; the other 30 residual fields remain intact (32 -> 31). This is an intervention diagnostic, not a deployment benchmark.",
        "",
    ]
    arrays, started = {}, time.perf_counter()
    for first, second in PAIRS:
        pair, sources = f"{first}_{second}", [models[first], models[second]]
        features = collect_graph(sources, data.calibration, args.device)
        specs, _ = graph_maps(features, sources[0].net.group, "concatenation", "cpu")
        model = ProjectionDiagnosticModel(sources, specs).eval()
        baseline, truth = predict(model, data.validation, args.device)
        target = truth[:, [TASKS.index(task) for task in (first, second)]]
        independent, _ = predict(
            MultiTaskModel(sources, sources[0], 0).eval(), [data.probe], args.device
        )
        model.capture_nodes = True
        probe, _ = predict(model, [data.probe], args.device)
        natural_trace = model.captured
        model.captured = {}
        repeated_probe, _ = predict(model, [data.probe], args.device)
        repeat_trace = model.captured
        model.capture_nodes = False
        torch.testing.assert_close(repeated_probe, probe, atol=1e-4, rtol=1e-5)
        repeat_errors = {
            n: [
                {
                    "max_absolute_error": float((after - before).abs().max()),
                    "relative_rms_error": float(
                        (after - before)
                        .square()
                        .sum()
                        .div(before.square().sum().clamp_min(1e-30))
                        .sqrt()
                    ),
                }
                for after, before in zip(v, natural_trace[n])
            ]
            for n, v in repeat_trace.items()
        }
        print(pair, "uncompressed_repeat_errors", repeat_errors, flush=True)
        torch.testing.assert_close(probe, independent, atol=1e-4, rtol=1e-6)
        info = {
            "tasks": [first, second],
            "independent_mae": (baseline - target).abs().mean(0).tolist(),
            "uncompressed_repeat_errors": repeat_errors,
            "variants": {},
        }
        report["pairs"][pair] = info
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        arrays[f"{pair}__independent"], arrays[f"{pair}__targets"] = (
            baseline.numpy(),
            target.numpy(),
        )
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"Original MAEs: {info['independent_mae'][0]:.6f} / {info['independent_mae'][1]:.6f}.",
                "",
                f"| Node | Projection | Training selection | Origins / fields | Correlation | Std ratio | Mean gap / pooled std | Raw selected-field relative RMS errors | {first} MAE | {second} MAE |",
                "|---|---|---|---|---:|---:|---:|---|---:|---:|",
            ]
        )
        for node in args.nodes:
            if node not in specs or node.startswith(("norm", "hidden")):
                raise ValueError(f"Expected a residual interface: {node}")
            candidates = single_pair_candidates(
                features[0][node], features[1][node], model.group, args.device, args.top_k
            )
            values = torch.cat([f[node] for f in features], -1).double()
            means, scales = values.mean((0, 1)), values.std((0, 1), unbiased=False)
            info.setdefault("moments", {})[node] = {"mean": means.tolist(), "std": scales.tolist()}
            for index, candidate in enumerate(candidates):
                width = specs[node]["source_fields"]
                selected = single_pair_spec(
                    width, model.group, candidate["members"], candidate["phase"]
                )
                for mode in args.modes:
                    model.maps[node.replace("/", "_")] = AffineFieldProjection(
                        model.group, width, selected["clusters"], means, scales, mode
                    )
                    model.enabled, model.statistics = {node}, {}
                    pred, _ = predict(model, data.validation, args.device)
                    if candidate["origins"][0] == candidate["origins"][1]:
                        untouched = 1 - candidate["origins"][0]
                        torch.testing.assert_close(
                            pred[:, untouched], baseline[:, untouched], atol=1e-4, rtol=1e-6
                        )
                    metric = {
                        "selection": candidate,
                        "map": selected,
                        "mae": (pred - target).abs().mean(0).tolist(),
                        "mae_vs_source_predictions": (pred - baseline).abs().mean(0).tolist(),
                        "mae_ratio_to_source": (
                            (pred - target).abs().mean(0) / (baseline - target).abs().mean(0)
                        ).tolist(),
                        "correlations": [
                            float(np.corrcoef(pred[:, i].numpy(), target[:, i].numpy())[0, 1])
                            for i in (0, 1)
                        ],
                        "validation_full_stream_relative_rms_errors": [
                            math.sqrt(record[3] / max(record[2], 1e-30))
                            for record in model.statistics.values()
                        ],
                    }
                    model.capture_nodes, model.captured = True, {}
                    predict(model, [data.probe], args.device)
                    metric["probe_stage_errors"] = {
                        n: [
                            float(
                                (after - before)
                                .square()
                                .sum()
                                .div(before.square().sum().clamp_min(1e-30))
                                .sqrt()
                            )
                            for after, before in zip(v, natural_trace[n])
                        ]
                        for n, v in model.captured.items()
                    }
                    if node == "middle/0":
                        for upstream in ("residual/0", "norm1/0", "attention/0"):
                            for origin, (after, before) in enumerate(
                                zip(model.captured[upstream], natural_trace[upstream])
                            ):
                                torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-5)
                                observed = metric["probe_stage_errors"][upstream][origin]
                                noise = repeat_errors[upstream][origin]["relative_rms_error"]
                                if observed > max(1e-6, 5 * noise):
                                    raise RuntimeError(
                                        f"Upstream change exceeds numerical noise: {pair}/{upstream}/{origin}: {observed} vs repeat {noise}"
                                    )
                    model.capture_nodes = False
                    metric["projection_mode"] = mode
                    metric["symmetry"] = symmetry(
                        model, data.probe, args.device, atol=1e-3, rtol=1e-5
                    )
                    if not metric["symmetry"]["within_tolerance"]:
                        raise RuntimeError(
                            f"Single-pair equivariance failure: {pair}/{node}/{index}"
                        )
                    name = f"{node}__candidate{index}" + (f"__{mode}" if mode != "raw" else "")
                    info["variants"][name] = metric
                    arrays[f"{pair}__{name}"] = pred.numpy()
                    rms = candidate["selected_field_relative_rms_errors"]
                    members = list(zip(candidate["origins"], candidate["fields"]))
                    lines.append(
                        f"| {node} | {mode} | {', '.join(candidate['labels'])} | {members} | {candidate['correlation']:.4f} | {candidate['std_ratio_second_over_first']:.3f} | {candidate['mean_gap_over_pooled_std']:.3f} | {rms[0]:.3f} / {rms[1]:.3f} | {metric['mae'][0]:.6f} | {metric['mae'][1]:.6f} |"
                    )
                    print(pair, name, metric, flush=True)
                    (args.output_dir / "summary.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        del features
        lines.append("")
    report["elapsed_seconds"] = time.perf_counter() - started
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_input_probe(args):
    """Paired counterfactuals at the first Platonic Transformer interface."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    parent = json.loads((args.parent_run / "summary.json").read_text())
    models, _, checkpoints, _ = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Parent checkpoint changed: {task}")
    with np.load(args.parent_run / "indices.npz") as indices:
        train, validation = indices["calibration"].copy(), indices["validation"].copy()
    assert not np.intersect1d(train, validation).size
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("run.py", "matching.py", "multitask_model.py", "coordinate_maps.py")
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "selection": "Reuse the previously training-selected top cross-correlation and minimum reconstruction pair at residual/0, including their original phases. No rematching or validation-based selection.",
            "operation": "One pair projection at embedding-only, position-only, or their sum. raw=UM, mean=centering before UM and restoring source means, scale=division before UM and restoring source scales, both=both corrections. Other fields are untouched.",
            "affine_scope": "Corrections are a diagnostic extension T^-1 U M T, not the original linear averaging/copying family. Per-field means/scales are shared over all group coordinates, so T commutes with the group action. No claim of a compact native Transformer or speedup.",
            "statistics": "Means and population standard deviations from training activations over the same sampled atoms and all group coordinates. Scale floor 1e-6. No labels or optimization.",
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# Where Platonic input compression starts failing",
        "",
        f"Same {len(train)} training and {len(validation)} validation molecules as {args.parent_run.name}. Source weights, field pairs, and phases fixed.",
        "",
        "Each intervention compresses one pair (32 to 31 fields), then reconstructs both source streams. Affine corrections use training-only statistics and are restored before downstream source operations. This is a diagnostic, not a deployment benchmark.",
        "",
    ]
    arrays, started = {}, time.perf_counter()
    old_predictions = np.load(args.parent_run / "predictions.npz")
    for first, second in PAIRS:
        pair, sources = f"{first}_{second}", [models[first], models[second]]
        features = collect_graph(sources, data.calibration, args.device, input_components=True)
        specs, _ = graph_maps(features, sources[0].net.group, "concatenation", "cpu")
        model = ProjectionDiagnosticModel(sources, specs).eval()
        baseline, truth = predict(model, data.validation, args.device)
        target = truth[:, [TASKS.index(t) for t in (first, second)]]
        torch.testing.assert_close(
            baseline,
            torch.from_numpy(old_predictions[f"{pair}__independent"]),
            atol=1e-4,
            rtol=1e-6,
        )
        model.capture_nodes = True
        probe_base, _ = predict(model, [data.probe], args.device)
        source_trace = model.captured
        model.capture_nodes = False
        info = {
            "tasks": [first, second],
            "independent_mae": (baseline - target).abs().mean(0).tolist(),
            "candidates": {},
        }
        report["pairs"][pair] = info
        arrays[f"{pair}__independent"], arrays[f"{pair}__targets"] = (
            baseline.numpy(),
            target.numpy(),
        )
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"Original MAEs: {info['independent_mae'][0]:.6f} / {info['independent_mae'][1]:.6f}.",
                "",
                f"| Fixed pair | Projected signal | Correction | {first} MAE | {second} MAE | First norm relative RMS error | First attention relative RMS error |",
                "|---|---|---|---:|---:|---|---|",
            ]
        )
        choices = [
            (name, metric["selection"])
            for name, metric in parent["pairs"][pair]["variants"].items()
            if name.startswith("residual/0__")
            and any(
                label in ("cross_correlation_rank1", "cross_min_relative_reconstruction")
                for label in metric["selection"]["labels"]
            )
        ]
        for old_name, selected in choices:
            candidate = {"selection": selected, "components": {}, "variants": {}}
            info["candidates"][old_name] = candidate
            width = specs["residual/0"]["source_fields"]
            pair_spec = single_pair_spec(width, model.group, selected["members"], selected["phase"])
            for node in ("embedding", "position", "residual/0"):
                values = torch.cat([source[node] for source in features], -1).double()
                means, scales = values.mean((0, 1)), values.std((0, 1), unbiased=False)
                sidx, tidx = selected["members"]
                x, y = (
                    values[..., sidx],
                    values[:, model.group.cayley_table[:, selected["phase"]], tidx],
                )
                xc, yc = x - x.mean(), y - y.mean()
                denom = xc.square().sum().sqrt() * yc.square().sum().sqrt()
                candidate["components"][node] = {
                    "selected_means": means[[sidx, tidx]].tolist(),
                    "selected_std": scales[[sidx, tidx]].tolist(),
                    "correlation_at_fixed_phase": (
                        float((xc * yc).sum() / denom) if denom > 1e-20 else None
                    ),
                    "selected_group_variance_fraction": [
                        float(
                            (v - v.mean(1, keepdim=True)).square().sum()
                            / ((v - v.mean()).square().sum().clamp_min(1e-30))
                        )
                        for v in (x, y)
                    ],
                }
                for mode in ("roundtrip", "raw", "mean", "scale", "both"):
                    mapping = AffineFieldProjection(
                        model.group, width, pair_spec["clusters"], means, scales, mode
                    )
                    model.maps[node.replace("/", "_")] = mapping
                    model.enabled, model.statistics = {node}, {}
                    model.capture_nodes, model.captured = True, {}
                    probe_prediction, _ = predict(model, [data.probe], args.device)
                    trace = {
                        name: [
                            {
                                "relative_rms_error": float(
                                    (after - before)
                                    .square()
                                    .sum()
                                    .div(before.square().sum().clamp_min(1e-30))
                                    .sqrt()
                                ),
                                "rmse": float((after - before).square().mean().sqrt()),
                            }
                            for after, before in zip(values, source_trace[name])
                        ]
                        for name, values in model.captured.items()
                    }
                    model.capture_nodes = False
                    if mode == "roundtrip":
                        torch.testing.assert_close(
                            probe_prediction, probe_base, atol=1e-4, rtol=1e-6
                        )
                        candidate["components"][node][
                            "normalization_roundtrip_max_prediction_error"
                        ] = float((probe_prediction - probe_base).abs().max())
                        continue
                    model.statistics = {}
                    prediction, _ = predict(model, data.validation, args.device)
                    if mode == "raw" and node == "residual/0":
                        torch.testing.assert_close(
                            prediction,
                            torch.from_numpy(old_predictions[f"{pair}__{old_name}"]),
                            atol=1e-4,
                            rtol=1e-6,
                        )
                    metric = {
                        "mae": (prediction - target).abs().mean(0).tolist(),
                        "mae_vs_source_predictions": (prediction - baseline).abs().mean(0).tolist(),
                        "probe_stage_errors": trace,
                        "projection_full_stream_relative_rms_error": [
                            math.sqrt(record[3] / max(record[2], 1e-30))
                            for record in model.statistics.values()
                        ],
                        "symmetry": symmetry(model, data.probe, args.device),
                    }
                    if metric["symmetry"]["max_absolute_error"] > 1e-3:
                        raise RuntimeError(
                            f"Input correction equivariance failure: {pair}/{node}/{mode}"
                        )
                    name = f"{node}__{mode}"
                    candidate["variants"][name] = metric
                    arrays[f"{pair}__{old_name}__{name}"] = prediction.numpy()
                    norm = [v["relative_rms_error"] for v in trace["norm1/0"]]
                    attention = [v["relative_rms_error"] for v in trace["attention/0"]]
                    lines.append(
                        f"| {', '.join(selected['labels'])} | {node} | {mode} | {metric['mae'][0]:.6f} | {metric['mae'][1]:.6f} | {norm[0]:.3g} / {norm[1]:.3g} | {attention[0]:.3g} / {attention[1]:.3g} |"
                    )
                    print(
                        pair,
                        old_name,
                        name,
                        {k: v for k, v in metric.items() if k != "probe_stage_errors"},
                        flush=True,
                    )
                    (args.output_dir / "summary.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        del features
        lines.append("")
    old_predictions.close()
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    report["elapsed_seconds"] = time.perf_counter() - started
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_width_sweep(args):
    """Nested raw/corrected compression at the same first residual interface."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    parent = json.loads((args.parent_run / "summary.json").read_text())
    selection_run = Path(parent["protocol"]["parent_run"])
    selection_parent = json.loads((selection_run / "summary.json").read_text())
    models, _, checkpoints, _ = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != selection_parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Source checkpoint changed: {task}")
    with np.load(args.parent_run / "indices.npz") as indices:
        train, validation = indices["calibration"].copy(), indices["validation"].copy()
    assert not np.intersect1d(train, validation).size
    widths = sorted(set(args.widths), reverse=True)
    source_fields = models["alpha"].net.hidden_dim // models["alpha"].net.group.G
    if not widths or not all(source_fields <= n <= 2 * source_fields for n in widths):
        raise ValueError(
            "Widths must lie between one source's width and both sources' combined width"
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": selection_parent["protocol"]["checkpoint_sha256"],
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("run.py", "matching.py", "coordinate_maps.py", "multitask_model.py")
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "interface": "residual/0: atomic embedding plus positional encoding, before the first transformer block",
            "widths": widths,
            "source_fields_per_model": source_fields,
            "group_order": models["alpha"].net.group.G,
            "matching": "One nested path per pair: seed with the same training-selected highest-correlation cross-source pair from the input probe, then continue local complete-link matching with alpha=0.3 beta=1.0, allowing within-source merges. Exactly the same memberships and phases for raw and corrected comparisons. No global residual tying because only one interface is changed.",
            "correction": "raw=UM; corrected=T^-1 U M T using fixed source-field means/std from training calibration, shared over group coordinates, scale floor 1e-6. No label fitting or validation-based selection.",
            "scope": "Only the first residual interface is compressed and reconstructed. The two original downstream source networks remain; interface width is not a parameter or inference saving claim.",
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# First-interface compression curve",
        "",
        f"Widths {widths}; {len(train)} training calibration and {len(validation)} fixed validation molecules, identical to {args.parent_run.name}.",
        "",
        f"Each source has {source_fields} regular fields. A single nested matching path is used for both raw and mean/scale-corrected projections. The first merge is the previous highest-correlation cross-source pair; subsequent merges use local complete-link matching. Only this interface changes; both downstream source networks are retained.",
        "",
    ]
    arrays, started = {}, time.perf_counter()
    previous = np.load(args.parent_run / "predictions.npz")
    for first, second in PAIRS:
        pair, sources = f"{first}_{second}", [models[first], models[second]]
        features = collect_graph(sources, data.calibration, args.device)
        specs, _ = graph_maps(features, sources[0].net.group, "concatenation", "cpu")
        values = torch.cat([f["residual/0"] for f in features], -1).double()
        means, scales = values.mean((0, 1)), values.std((0, 1), unbiased=False)
        old_name, old_candidate = next(
            (name, c)
            for name, c in parent["pairs"][pair]["candidates"].items()
            if "cross_correlation_rank1" in c["selection"]["labels"]
        )
        seed = {
            "members": old_candidate["selection"]["members"],
            "phase": old_candidate["selection"]["phase"],
        }
        table = correlations(
            features[0]["residual/0"],
            features[1]["residual/0"],
            sources[0].net.group,
            args.device,
            combined=True,
        )
        _, path = zip_clusters(
            table, sources[0].net.group, alpha=0.3, beta=1.0, target_widths=widths, first_pair=seed
        )
        model = ProjectionDiagnosticModel(sources, specs).eval()
        baseline, truth = predict(model, data.validation, args.device)
        target = truth[:, [TASKS.index(t) for t in (first, second)]]
        torch.testing.assert_close(
            baseline, torch.from_numpy(previous[f"{pair}__independent"]), atol=1e-4, rtol=1e-6
        )
        source_mae = (baseline - target).abs().mean(0)
        info = {
            "tasks": [first, second],
            "independent_mae": source_mae.tolist(),
            "constant_training_mean_mae": (target - torch.stack([m.shift for m in sources]))
            .abs()
            .mean(0)
            .tolist(),
            "matching_path": path,
            "training_field_means": means.tolist(),
            "training_field_std": scales.tolist(),
            "variants": {},
        }
        report["pairs"][pair] = info
        arrays[f"{pair}__independent"], arrays[f"{pair}__targets"] = (
            baseline.numpy(),
            target.numpy(),
        )
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"Original MAEs: {source_mae[0]:.6f} / {source_mae[1]:.6f}.",
                f"Training-mean constant MAEs: {info['constant_training_mean_mae'][0]:.6f} / {info['constant_training_mean_mae'][1]:.6f}.",
                "",
                f"| Fields left | Scalar channels | Projection | {first} MAE | {second} MAE | MAE / original | Reconstruction relative RMS |",
                "|---:|---:|---|---:|---:|---|---|",
            ]
        )
        for width in widths:
            snapshot = path["snapshots"][width]
            for mode, label in (("raw", "raw"), ("both", "corrected")):
                model.maps["residual_0"] = AffineFieldProjection(
                    model.group, source_fields, snapshot["clusters"], means, scales, mode
                )
                model.enabled, model.statistics = {"residual/0"}, {}
                prediction, _ = predict(model, data.validation, args.device)
                if width == 2 * source_fields:
                    torch.testing.assert_close(prediction, baseline, atol=1e-4, rtol=1e-6)
                if width == 2 * source_fields - 1:
                    torch.testing.assert_close(
                        prediction,
                        torch.from_numpy(previous[f"{pair}__{old_name}__residual/0__{mode}"]),
                        atol=1e-4,
                        rtol=1e-6,
                    )
                mae = (prediction - target).abs().mean(0)
                metric = {
                    "fields": width,
                    "scalar_channels": width * model.group.G,
                    "mae": mae.tolist(),
                    "mae_ratio_to_source": (mae / source_mae).tolist(),
                    "mae_vs_source_predictions": (prediction - baseline).abs().mean(0).tolist(),
                    "projection_full_stream_relative_rms_error": [
                        math.sqrt(r[3] / max(r[2], 1e-30)) for r in model.statistics.values()
                    ],
                    "symmetry": symmetry(model, data.probe, args.device),
                }
                if metric["symmetry"]["max_absolute_error"] > 1e-3:
                    raise RuntimeError(f"Width-sweep equivariance failure: {pair}/{width}/{label}")
                name = f"width{width}__{label}"
                info["variants"][name] = metric
                arrays[f"{pair}__{name}"] = prediction.numpy()
                ratios, rms = (
                    metric["mae_ratio_to_source"],
                    metric["projection_full_stream_relative_rms_error"],
                )
                lines.append(
                    f"| {width} | {metric['scalar_channels']} | {label} | {mae[0]:.6f} | {mae[1]:.6f} | {ratios[0]:.3f} / {ratios[1]:.3f} | {rms[0]:.3f} / {rms[1]:.3f} |"
                )
                print(pair, name, metric, flush=True)
                (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
                (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        del features
        lines.append("")
    previous.close()
    fig, axes = plt.subplots(1, len(PAIRS), figsize=(14, 4.2), squeeze=False)
    for ax, (pair, info) in zip(axes[0], report["pairs"].items()):
        for column, task in enumerate(info["tasks"]):
            for label, style in (("raw", "--"), ("corrected", "-")):
                y = [
                    info["variants"][f"width{w}__{label}"]["mae_ratio_to_source"][column]
                    for w in widths
                ]
                ax.plot(
                    widths,
                    y,
                    marker="o",
                    linestyle=style,
                    color=f"C{column}",
                    label=f"{task}: {label}",
                )
        ax.axhline(1, color="0.5", linewidth=0.8)
        ax.set(
            xlim=(max(widths), min(widths)),
            xticks=widths,
            yscale="log",
            xlabel="Regular fields remaining",
            ylabel="MAE / original specialist MAE",
            title=pair.replace("_", " / "),
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("One input interface only; fixed matching path, raw vs mean/scale corrected")
    fig.tight_layout()
    fig.savefig(args.output_dir / "compression_curve.png", dpi=180)
    fig.savefig(args.output_dir / "compression_curve.pdf")
    plt.close(fig)
    report["elapsed_seconds"] = time.perf_counter() - started
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_block_probe(args):
    """Extend corrected compression through block 1, with isolated alternatives."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    parent = json.loads((args.parent_run / "summary.json").read_text())
    models, _, checkpoints, _ = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Source checkpoint changed: {task}")
    with np.load(args.parent_run / "indices.npz") as indices:
        train, validation = indices["calibration"].copy(), indices["validation"].copy()
    assert not np.intersect1d(train, validation).size
    widths = sorted(set(args.widths), reverse=True)
    channels = models["alpha"].net.hidden_dim // models["alpha"].net.group.G
    if not widths or any(
        str(w) not in parent["pairs"]["alpha_mu"]["matching_path"]["snapshots"] for w in widths
    ):
        raise ValueError("Widths must be snapshots of the parent input compression path")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    base = ["residual/0", "middle/0", "residual/1"]
    profiles = {
        "input_only": ["residual/0"],
        "add_attention_residual": ["residual/0", "middle/0"],
        "block_residuals": base,
        "add_ffn_pre": base + ["hidden/0"],
        "ffn_post_alternative": base + ["posthidden/0"],
        "norm1_output_alternative": base + ["norm1/0"],
        "norm2_output_alternative": base + ["norm2/0"],
        "both_norm_outputs": base + ["norm1/0", "norm2/0"],
        "all_pre": base + ["norm1/0", "norm2/0", "hidden/0"],
        "block_residuals_local": base,
    }
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": parent["protocol"]["checkpoint_sha256"],
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n)
                for n in (
                    "run.py",
                    "matching.py",
                    "multitask_model.py",
                    "coordinate_maps.py",
                    "runtime.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "widths": widths,
            "profiles": profiles,
            "input_maps": "Exact parent maps at each width; input_only must reproduce the previous sweep on full diagnostic validation.",
            "residual_maps": "Reuse input memberships/phases through block 1, with fixed natural-source training moments at each interface. The local alternative rematches only middle/0 and residual/1 on their source training activations. Added branches are evaluated in source coordinates, implementing transformed skips without presuming literal merged identities.",
            "norm_maps": "Norm-output alternatives reuse the same field memberships/phases as input. Source per-frame LayerNorms remain unchanged and run on reconstructed inputs. These tests assess additional compression, not whether LayerNorm is inherently unmergeable.",
            "hidden_maps": "Match pre-GELU source activations independently, with alpha=0.3 beta=1.0. Target hidden width has the same fractional reduction as residual width. The post-GELU alternative uses identical memberships/phases and moments measured at its own projection location.",
            "modes": "Raw UM and corrected affine T^-1 U M T use identical maps. All moments are training-only; no label fitting or optimization.",
            "attention": "Both complete source attention/RoPE computations retained; no head, Q/K/V, frequency, or normalization parameter averages.",
            "scope": "Explicit two-source operation reference. Affine unmerges need not commute with GELU; source activations and transformed skips remain explicit. No compact native Transformer or inference-saving claim.",
            "symmetry_tolerance": {"atol": 1e-3, "rtol": 1e-5},
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# First Transformer block: step-by-step compression",
        "",
        f"Same {len(train)} training calibration and {len(validation)} validation molecules as {args.parent_run.name}.",
        "",
        "The first three profiles cumulatively add input, post-attention residual, then block-output compression. Later profiles are separate additions/alternatives to block_residuals. Source LayerNorm and coupled attention operations are retained intact. Only the selected first-block interfaces are projected; the suffix is unchanged.",
        "",
        "Residual width 32 is a full concatenation correctness control. Hidden widths scale proportionally (128, 112, 64 fields for residual widths 32, 28, 16). This diagnostic does not assert compact execution.",
        "",
    ]
    previous = np.load(args.parent_run / "predictions.npz")
    arrays, started = {}, time.perf_counter()
    for first, second in PAIRS:
        pair, sources = f"{first}_{second}", [models[first], models[second]]
        features = collect_graph(sources, data.calibration, args.device, preactivations=True)
        specs, _ = graph_maps(features, sources[0].net.group, "concatenation", "cpu")
        group = sources[0].net.group
        moments = {}
        for node in (
            "residual/0",
            "middle/0",
            "residual/1",
            "norm1/0",
            "norm2/0",
            "prehidden/0",
            "hidden/0",
        ):
            values = torch.cat([f[node] for f in features], -1).double()
            moments[node] = values.mean((0, 1)), values.std((0, 1), unbiased=False)
        hidden_channels = features[0]["prehidden/0"].shape[-1]
        hidden_widths = [
            2 * hidden_channels * w // (2 * channels)
            for w in sorted(set(widths + [2 * channels]), reverse=True)
        ]
        hidden_corr = correlations(
            features[0]["prehidden/0"],
            features[1]["prehidden/0"],
            group,
            args.device,
            combined=True,
        )
        _, hidden_path = zip_clusters(
            hidden_corr, group, alpha=0.3, beta=1.0, target_widths=hidden_widths
        )
        local_paths = {}
        for node in ("middle/0", "residual/1"):
            corr = correlations(
                features[0][node], features[1][node], group, args.device, combined=True
            )
            _, local_paths[node] = zip_clusters(
                corr,
                group,
                alpha=0.3,
                beta=1.0,
                target_widths=sorted(set(widths + [2 * channels]), reverse=True),
            )
        model = ProjectionDiagnosticModel(sources, specs).eval()
        baseline, truth = predict(model, data.validation, args.device)
        target = truth[:, [TASKS.index(t) for t in (first, second)]]
        torch.testing.assert_close(
            baseline, torch.from_numpy(previous[f"{pair}__independent"]), atol=1e-4, rtol=1e-6
        )
        model.capture_nodes = True
        predict(model, [data.probe], args.device)
        natural_trace = model.captured
        model.capture_nodes = False
        info = {
            "tasks": [first, second],
            "independent_mae": (baseline - target).abs().mean(0).tolist(),
            "hidden_matching": hidden_path,
            "local_residual_matching": local_paths,
            "moments": {
                n: {"mean": m.tolist(), "std": sd.tolist()} for n, (m, sd) in moments.items()
            },
            "variants": {},
        }
        report["pairs"][pair] = info
        arrays[f"{pair}__independent"], arrays[f"{pair}__targets"] = (
            baseline.numpy(),
            target.numpy(),
        )
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"Original MAEs: {info['independent_mae'][0]:.6f} / {info['independent_mae'][1]:.6f}.",
                "",
                f"| Fields | Projection | Profile | {first} MAE | {second} MAE | MAE / original |",
                "|---:|---|---|---:|---:|---|",
            ]
        )
        for width in sorted(set(widths + [2 * channels]), reverse=True):
            if width == 2 * channels:
                clusters = specs["residual/0"]["clusters"]
                cases = {"all_pre": profiles["all_pre"]}
            else:
                clusters = parent["pairs"][pair]["matching_path"]["snapshots"][str(width)][
                    "clusters"
                ]
                cases = profiles
            hwidth = 2 * hidden_channels * width // (2 * channels)
            for mode, label in (("raw", "raw"), ("both", "corrected")):
                for name, enabled in cases.items():
                    for node in ("residual/0", "middle/0", "residual/1", "norm1/0", "norm2/0"):
                        chosen = (
                            local_paths[node]["snapshots"][width]["clusters"]
                            if name == "block_residuals_local" and node in local_paths
                            else clusters
                        )
                        model.maps[node.replace("/", "_")] = AffineFieldProjection(
                            group, channels, chosen, *moments[node], mode
                        )
                    hnode = "hidden/0" if "posthidden/0" in enabled else "prehidden/0"
                    model.maps["hidden_0"] = AffineFieldProjection(
                        group,
                        hidden_channels,
                        hidden_path["snapshots"][hwidth]["clusters"],
                        *moments[hnode],
                        mode,
                    )
                    model.enabled, model.statistics = set(enabled), {}
                    prediction, _ = predict(model, data.validation, args.device)
                    if width == 2 * channels:
                        torch.testing.assert_close(prediction, baseline, atol=1e-4, rtol=1e-6)
                    if name == "input_only":
                        torch.testing.assert_close(
                            prediction,
                            torch.from_numpy(previous[f"{pair}__width{width}__{label}"]),
                            atol=1e-4,
                            rtol=1e-6,
                        )
                    projection_errors = {
                        n: math.sqrt(r[3] / max(r[2], 1e-30)) for n, r in model.statistics.items()
                    }
                    model.capture_nodes, model.captured = True, {}
                    predict(model, [data.probe], args.device)
                    trace = {
                        n: [
                            {
                                "relative_rms_error": float(
                                    (a - b)
                                    .square()
                                    .sum()
                                    .div(b.square().sum().clamp_min(1e-30))
                                    .sqrt()
                                ),
                                "rmse": float((a - b).square().mean().sqrt()),
                            }
                            for a, b in zip(v, natural_trace[n])
                        ]
                        for n, v in model.captured.items()
                    }
                    model.capture_nodes = False
                    mae = (prediction - target).abs().mean(0)
                    metric = {
                        "projected_nodes": enabled,
                        "mae": mae.tolist(),
                        "mae_ratio_to_source": (mae / (baseline - target).abs().mean(0)).tolist(),
                        "projection_relative_rms_error": projection_errors,
                        "probe_stage_errors": trace,
                        "symmetry": symmetry(model, data.probe, args.device, atol=1e-3, rtol=1e-5),
                    }
                    if not metric["symmetry"]["within_tolerance"]:
                        raise RuntimeError(
                            f"First-block equivariance failure: {pair}/{width}/{label}/{name}"
                        )
                    key = f"width{width}__{label}__{name}"
                    info["variants"][key] = metric
                    arrays[f"{pair}__{key}"] = prediction.numpy()
                    ratios = metric["mae_ratio_to_source"]
                    lines.append(
                        f"| {width} | {label} | {name} | {mae[0]:.6f} | {mae[1]:.6f} | {ratios[0]:.3f} / {ratios[1]:.3f} |"
                    )
                    print(
                        pair,
                        key,
                        {k: v for k, v in metric.items() if k != "probe_stage_errors"},
                        flush=True,
                    )
                    (args.output_dir / "summary.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        del features
        lines.append("")
    previous.close()
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    report["elapsed_seconds"] = time.perf_counter() - started
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_self_check(args):
    """Separate matching recovery from graph absorption using exact duplicates."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if args.calibration_examples < 1 or args.validation_examples < 1:
        raise ValueError("Calibration and validation sizes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, _, checkpoints, splits = load_sources()
    train, validation = (
        splits["train"][: args.calibration_examples],
        splits["val"][: args.validation_examples],
    )
    assert not np.intersect1d(train, validation).size
    data = prepare_data(models["alpha"], validation, train)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    report = {
        "protocol": {
            "checkpoints": checkpoints,
            "checkpoint_sha256": {task: file_hash(path) for task, path in checkpoints.items()},
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("run.py", "matching.py", "coordinate_maps.py", "multitask_model.py")
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "gauge_seed": args.gauge_seed,
            "shared_depths": args.shared_depths,
            "atol": 1e-4,
            "rtol": 1e-6,
            "test_evaluated": False,
            "fitting": False,
            "matching": "Unchanged group-aware matcher, alpha=0.3 beta=1.0, all-depth tied residual map. Oracle maps use the known inverse coordinate transformation.",
            "cases": [
                "identical checkpoint",
                "same checkpoint with exact residual, FFN, readout and attention/RoPE coordinate transformations",
            ],
        },
        "tasks": {},
    }
    lines = [
        "# Trained-checkpoint self-merge controls",
        "",
        f"{len(train)} training calibration molecules; {len(validation)} fixed validation molecules. No fitting or test evaluation.",
        "",
        "Both outputs must reproduce the same original specialist within atol=1e-4, rtol=1e-6. Oracle maps bypass matching only; they use the same graph construction and compression widths.",
        "",
        "| Task | Copy | Maps | Shared blocks | Output 1 MAE | Output 2 MAE | Max prediction error vs source | Passed |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    arrays, passed = {}, True
    started = time.perf_counter()

    def compare(actual, expected):
        finite = torch.isfinite(actual).all().item()
        return {
            "passed": bool(finite and torch.isclose(actual, expected, atol=1e-4, rtol=1e-6).all()),
            "max_absolute_error": float((actual - expected).abs().max()),
            "mean_absolute_error": float((actual - expected).abs().mean()),
            "elements_outside_tolerance": int(
                (~torch.isclose(actual, expected, atol=1e-4, rtol=1e-6)).sum()
            ),
        }

    for task in args.tasks:
        source = models[task]
        original, truth = predict(source, data.validation, args.device, specialist=True)
        target = truth[:, TASKS.index(task)]
        reference = original[:, None].expand(-1, 2)
        task_info = {"source_mae": float((original - target).abs().mean()), "cases": {}}
        report["tasks"][task] = task_info
        arrays[f"{task}__source"], arrays[f"{task}__target"] = original.numpy(), target.numpy()
        for case in ("identical", "reparameterized"):
            transformed = copy.deepcopy(source)
            plans = None
            if case == "reparameterized":
                plans = random_model_coordinates(
                    transformed, torch.Generator().manual_seed(args.gauge_seed)
                )
                torch.save(plans, args.output_dir / f"{task}__known_coordinate_plans.pt")
            copy_prediction, _ = predict(transformed, data.validation, args.device, specialist=True)
            case_info = {"source_equivalence": compare(copy_prediction, original), "variants": {}}
            task_info["cases"][case] = case_info
            print(task, case, "source_equivalence", case_info["source_equivalence"], flush=True)
            passed &= case_info["source_equivalence"]["passed"]
            if not case_info["source_equivalence"]["passed"]:
                case_info["skipped"] = (
                    "Copy is not numerically equivalent to its source; merging would not be an interpretable control"
                )
                continue
            sources = [source, transformed]
            features = collect_graph(sources, data.calibration, args.device)
            automatic, diagnostics = graph_maps(
                features, source.net.group, "groupaware", args.device
            )
            oracle = oracle_graph_maps(features, source.net.group, plans)
            case_info["matching_diagnostics"] = diagnostics
            for method, specs in (("automatic", automatic), ("oracle", oracle)):
                reconstruction = {}
                with torch.inference_mode():
                    for name, spec in specs.items():
                        if name.startswith(("norm1/", "norm2/")):
                            continue
                        mapping = FieldMap(
                            source.net.group, spec["source_fields"], spec["clusters"]
                        )
                        values = [features[i][name].flatten(-2) for i in (0, 1)]
                        rebuilt = mapping.unmerge(mapping.merge(*values))
                        reconstruction[name] = [
                            {
                                "relative_rms_error": float(
                                    (x - y)
                                    .square()
                                    .sum()
                                    .div(x.square().sum().clamp_min(1e-30))
                                    .sqrt()
                                ),
                                "max_absolute_error": float((x - y).abs().max()),
                            }
                            for x, y in zip(values, rebuilt)
                        ]
                case_info[f"{method}_maps"] = specs
                case_info[f"{method}_reconstruction"] = reconstruction
                for depth in args.shared_depths:
                    model = GraphZipitModel(sources, specs, depth).eval()
                    prediction, _ = predict(model, data.validation, args.device)
                    metric = compare(prediction, reference)
                    metric["output_mae"] = (prediction - target[:, None]).abs().mean(0).tolist()
                    metric["symmetry"] = symmetry(model, data.probe, args.device)
                    metric["passed"] &= metric["symmetry"]["max_absolute_error"] < 1e-3
                    name = f"{method}_shared{depth}"
                    path = args.output_dir / f"{task}__{case}__{name}.pt"
                    metric["reload_max_prediction_error"] = save_checked(
                        model,
                        path,
                        {"task": task, "case": case, "variant": name},
                        data.probe,
                        args.device,
                    )
                    case_info["variants"][name] = metric
                    passed &= metric["passed"]
                    arrays[f"{task}__{case}__{name}"] = prediction.numpy()
                    lines.append(
                        f"| {task} | {case} | {method} | {depth} | {metric['output_mae'][0]:.8f} | {metric['output_mae'][1]:.8f} | {metric['max_absolute_error']:.8g} | {metric['passed']} |"
                    )
                    print(task, case, name, metric, flush=True)
                    (args.output_dir / "summary.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
            del features
    report["passed"] = bool(passed)
    report["elapsed_seconds"] = time.perf_counter() - started
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    lines.extend(["", f"All controls passed: **{bool(passed)}**."])
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"passed": bool(passed), "elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_diagnose(args):
    """Isolate each projection using the exact maps from a completed graph run."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    parent = json.loads((args.parent_run / "summary.json").read_text())
    models, _, _, splits = load_sources(parent["protocol"]["checkpoints"])
    for task, path in parent["protocol"]["checkpoints"].items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Source checkpoint changed since matching: {task}")
    if args.validation_examples < 1:
        raise ValueError("Need positive validation-examples")
    indices = splits["val"][: args.validation_examples]
    if len(indices) == 0:
        raise ValueError("Need positive validation-examples")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", validation=indices)
    data = prepare_data(models["alpha"], indices)
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_summary_sha256": file_hash(args.parent_run / "summary.json"),
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("run.py", "multitask_model.py", "coordinate_maps.py")
            },
            "validation_examples": len(indices),
            "test_evaluated": False,
            "fitting": False,
            "mode": args.mode,
            "projection": "Run intact specialists in parallel; insert U M at selected interfaces only. All predeclared interventions reported.",
            "hidden_projection": "hidden/i is before GELU, reproducing actual linear1 absorption. posthidden/i instead projects after GELU, a diagnostic alternative matched to calibration activations.",
            "reconstruction_metrics": "Measured on inputs actually reaching each enabled projection; global RMS relative to input RMS and global centered standard deviation. Cumulative inputs can differ from natural source activations.",
        },
        "pairs": {},
    }
    lines = [
        "# Isolated compression diagnostics",
        "",
        f"{len(indices)} fixed validation molecules; no fitting, no test evaluation. Maps reused from {args.parent_run.name} ({args.mode}).",
        "",
        "Single interventions change exactly one interface. Cumulative interventions add projections in forward order. Hidden projections act before GELU unless marked posthidden.",
        "",
    ]
    arrays = {}
    start = time.perf_counter()
    for first, second in PAIRS:
        pair = f"{first}_{second}"
        sources = [models[first], models[second]]
        depth = len(sources[0].net.layers)
        specs = parent["pairs"][pair]["matching"][args.mode]["nodes"]
        model = ProjectionDiagnosticModel(sources, specs).eval()
        nodes = ["residual/0"]
        for i in range(depth):
            nodes.extend([f"middle/{i}", f"hidden/{i}", f"residual/{i+1}"])
        # Cross-check the explicit intervention implementation against both endpoints.
        baseline, _ = predict(model, [data.probe], args.device)
        reference, _ = predict(
            MultiTaskModel(sources, sources[0], 0).eval(), [data.probe], args.device
        )
        torch.testing.assert_close(baseline, reference, atol=1e-4, rtol=1e-6)
        model.enabled = set(nodes)
        expanded, _ = predict(model, [data.probe], args.device)
        wrapped = load_bundle(args.parent_run / f"{pair}__graph_{args.mode}_shared{depth}.pt")
        expected, _ = predict(wrapped, [data.probe], args.device)
        # Different affine summation orders can magnify rounding in unstable merges.
        torch.testing.assert_close(expanded, expected, atol=2e-3, rtol=2e-4)
        checks = {
            "disabled_projection_vs_independent_max_error": float(
                (baseline - reference).abs().max()
            ),
            "all_projections_vs_wrapped_graph_max_error": float((expanded - expected).abs().max()),
        }
        del wrapped
        variants = [("independent", [])]
        variants.extend((f"single:{node}", [node]) for node in nodes)
        variants.extend((f"cumulative:{node}", nodes[: i + 1]) for i, node in enumerate(nodes))
        variants.extend((f"single:posthidden/{i}", [f"posthidden/{i}"]) for i in range(depth))
        variants.extend(
            [
                ("residual_only", [n for n in nodes if not n.startswith("hidden/")]),
                ("hidden_only", [n for n in nodes if n.startswith("hidden/")]),
            ]
        )
        info = {"tasks": [first, second], "checks": checks, "variants": {}}
        report["pairs"][pair] = info
        lines.extend(
            [
                f"## {first} / {second}",
                "",
                f"| Intervention | {first} MAE | {second} MAE |",
                "|---|---:|---:|",
            ]
        )
        columns = [TASKS.index(task) for task in (first, second)]
        reference = None
        for name, enabled in variants:
            model.enabled, model.statistics = set(enabled), {}
            pred, truth = predict(model, data.validation, args.device)
            if reference is None:
                reference = pred
            metric = {"projected_nodes": enabled, "tasks": {}, "reconstruction": {}}
            for column, task in enumerate((first, second)):
                metric["tasks"][task] = {
                    "mae": float((pred[:, column] - truth[:, columns[column]]).abs().mean()),
                    "mae_vs_source_predictions": float(
                        (pred[:, column] - reference[:, column]).abs().mean()
                    ),
                    "correlation": float(
                        np.corrcoef(pred[:, column].numpy(), truth[:, columns[column]].numpy())[
                            0, 1
                        ]
                    ),
                }
            for node, (count, total, energy, error) in model.statistics.items():
                metric["reconstruction"][node] = {
                    "elements": int(count),
                    "rmse": math.sqrt(error / count),
                    "relative_rms_error": math.sqrt(error / max(energy, 1e-30)),
                    "error_over_centered_rms": math.sqrt(
                        error / max(energy - total * total / count, 1e-30)
                    ),
                }
            info["variants"][name] = metric
            arrays[f"{pair}__{name}"] = pred.numpy()
            lines.append(
                f"| {name} | {metric['tasks'][first]['mae']:.6f} | {metric['tasks'][second]['mae']:.6f} |"
            )
            print(pair, name, metric, flush=True)
            (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        lines.extend(
            [
                "",
                "Single-projection reconstruction errors, relative to each original stream's RMS:",
                "",
                f"| Projection | {first} relative RMS error | {second} relative RMS error |",
                "|---|---:|---:|",
            ]
        )
        for name, metric in info["variants"].items():
            if name.startswith("single:"):
                node = metric["projected_nodes"][0]
                errors = [
                    metric["reconstruction"][f"{node}/source{i}"]["relative_rms_error"]
                    for i in (0, 1)
                ]
                lines.append(f"| {node} | {errors[0]:.4f} | {errors[1]:.4f} |")
        lines.append("")
        arrays[f"{pair}__targets"] = truth[:, columns].numpy()
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    report["elapsed_seconds"] = time.perf_counter() - start
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "complete.json").write_text(
        json.dumps({"elapsed_seconds": report["elapsed_seconds"]}) + "\n"
    )


def run_benchmark(args):
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    epochs = (
        config["training"]["epochs"] if args.epochs_to_estimate is None else args.epochs_to_estimate
    )
    if epochs < 1:
        raise ValueError("epochs-to-estimate must be positive")
    if config.get("logging", {}).get("enabled", False):
        raise ValueError("Timing requires logging.enabled=false for CSV metrics")
    if config.get("testing", {}).get("resume_ckpt") or config.get("testing", {}).get("test_ckpt"):
        raise ValueError("Timing requires a fresh training configuration")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    command = [
        sys.executable,
        str(ROOT / ".deps/PlatonicTransformers/meta_main.py"),
        "qm9_regr",
        "--config",
        str(config_path),
        "--training.epochs",
        "1",
        "--testing.run_test",
        "false",
        "--system.output_dir",
        str(output_dir),
    ]
    print(f"Timing one full epoch; projecting {epochs} epochs per seed.", flush=True)
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    wall_seconds = time.perf_counter() - started
    complete = json.loads((output_dir / "complete.json").read_text())
    if complete["epochs_completed"] != 1:
        raise RuntimeError("Timing run did not complete exactly one epoch")
    csv_paths = list((output_dir / "metrics").glob("version_*/metrics.csv"))
    if len(csv_paths) != 1:
        raise RuntimeError("Expected one CSV metrics file; use logging.enabled=false")
    with csv_paths[0].open(newline="") as stream:
        times = [
            float(row["timing/total_training_min"]) * 60
            for row in csv.DictReader(stream)
            if row.get("timing/total_training_min")
        ]
    if len(times) != 1 or not math.isfinite(times[0]) or times[0] <= 0:
        raise RuntimeError("Expected one positive full-epoch timing measurement")
    epoch_seconds = times[0]
    startup_seconds = max(0.0, wall_seconds - epoch_seconds)
    projected_seconds = startup_seconds + epochs * epoch_seconds
    report = {
        "config": str(config_path),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "measured_epochs": 1,
        "planned_epochs_per_seed": epochs,
        "measured_process_wall_seconds": wall_seconds,
        "measured_train_and_validation_epoch_seconds": epoch_seconds,
        "startup_and_shutdown_seconds": startup_seconds,
        "projected_wall_hours_per_seed": projected_seconds / 3600,
        "projected_wall_hours_per_seed_with_20_percent_margin": projected_seconds * 1.2 / 3600,
        "projected_gpu_hours_two_seeds": (
            2 * projected_seconds / 3600 if config["system"]["gpus"] == 1 else None
        ),
        "note": "Single-epoch extrapolation including validation/checkpointing; excludes queue time. "
        "First-epoch warmup and filesystem variability can affect the estimate. "
        "Two concurrent one-GPU seeds have similar wall time but double GPU hours.",
    }
    (output_dir / "timing_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(
        f"Estimated wall time per seed: {projected_seconds / 3600:.2f} hours; "
        f"with 20% margin: {projected_seconds * 1.2 / 3600:.2f} hours."
    )


def run_zipit_comparison(args):
    """Compare scalar/phase-blind/group-aware projections with one source adapter."""
    from matching import scalar_graph_maps
    from coordinate_maps import ScalarProjection

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, _, checkpoints, splits = load_sources()
    train = splits["train"][: args.calibration_examples]
    validation = splits["val"][: args.validation_examples or None]
    assert not np.intersect1d(train, validation).size
    data = prepare_data(models["alpha"], validation, train)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    report = {
        "protocol": {
            "checkpoints": checkpoints,
            "checkpoint_sha256": {t: file_hash(p) for t, p in checkpoints.items()},
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n)
                for n in (
                    "run.py",
                    "matching.py",
                    "coordinate_maps.py",
                    "multitask_model.py",
                    "matcher_audit.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "shared_depths": args.shared_depths,
            "alpha": 0.3,
            "beta": 1.0,
            "methods": ["original_scalar", "phaseblind", "groupaware"],
            "scope": "Same explicit source operation adapter and selected projection nodes for all methods. Entire source attention, LayerNorm, positional operations and task readouts retained. No claim of compact execution or parameter savings.",
            "matching": "Tied residual map across all additions; FFN hidden maps per layer. Original uses unchanged official scalar matcher on expanded channels and its epsilon-normalized coefficients. Other methods use the existing whole-field matcher, identity/all right alignments respectively. All use existing QM9 Pearson normalization and alpha=.3 beta=1.",
            "evaluation": "Per-property native MAE; unweighted mean of MAE/specialist MAE for dimensionless aggregation. Joint classification accuracy does not apply to different physical properties.",
            "fitting": False,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# Platonic Transformer: matched ZipIt comparison",
        "",
        report["protocol"]["scope"],
        "",
        report["protocol"]["evaluation"],
        "",
        "| Pair | Method | Prefix blocks | Task A MAE | Task B MAE | Mean / specialist | Max rotation error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    arrays = {}

    checked_sources = set()

    def make(sources, field_specs, selected, method, depth):
        model = ProjectionDiagnosticModel(sources, field_specs).eval()
        if method == "original_scalar":
            for name, spec in selected.items():
                model.maps[name.replace("/", "_")] = ScalarProjection(
                    spec["source_channels"], spec["clusters"], spec["weights"]
                )
        model.enabled = {"residual/0"} if depth else set()
        for i in range(depth):
            model.enabled.update((f"middle/{i}", f"hidden/{i}", f"residual/{i+1}"))
        return model

    for first, second in PAIRS:
        pair, sources = f"{first}_{second}", [models[first], models[second]]
        columns = [TASKS.index(t) for t in (first, second)]
        features = collect_graph(sources, data.calibration, args.device)
        concat, _ = graph_maps(features, sources[0].net.group, "concatenation", "cpu")
        baseline = make(sources, concat, concat, "phaseblind", 0)
        reference, truth = predict(baseline, data.validation, args.device)
        target = truth[:, columns]
        source_mae = (reference - target).abs().mean(0)
        # Check against independently evaluated specialists, not just adapter outputs.
        independent = torch.stack(
            [predict(m, data.validation, args.device, specialist=True)[0] for m in sources], -1
        )
        torch.testing.assert_close(reference, independent, atol=1e-4, rtol=1e-5)
        for task, source, source_features in zip((first, second), sources, features):
            if task in checked_sources:
                continue
            copy_features = [source_features, source_features]
            copy_concat, _ = graph_maps(copy_features, source.net.group, "concatenation", "cpu")
            known = {}
            for name, values in source_features.items():
                if name.startswith(("norm1/", "norm2/")):
                    continue
                width = values.shape[1] * values.shape[2]
                known[name] = {
                    "source_channels": width,
                    "clusters": [[i, width + i] for i in range(width)],
                    "weights": [1 / (2 + 1e-5)] * (2 * width),
                }
            control = make([source, source], copy_concat, known, "original_scalar", 4)
            actual, _ = predict(control, [data.probe], args.device)
            expected, _ = predict(source, [data.probe], args.device, specialist=True)
            expected = expected[:, None].expand(-1, 2)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=5e-4)
            report.setdefault("scalar_copy_transport_controls", {})[task] = {
                "passed": True,
                "max_prediction_error": float((actual - expected).abs().max()),
                "scope": "Known correspondence verifies adapter transport; automatic independent matching quality is not an exact recovery guarantee.",
            }
            checked_sources.add(task)
            del control
        item = {
            "tasks": [first, second],
            "specialist_mae": source_mae.tolist(),
            "variants": {},
            "matching_diagnostics": {},
        }
        report["pairs"][pair] = item
        arrays[f"{pair}__truth"], arrays[f"{pair}__independent"] = target.numpy(), reference.numpy()
        lines.append(
            f"| {pair} | independent | 0 | {source_mae[0]:.6f} | {source_mae[1]:.6f} | 1.000 | - |"
        )
        for method in report["protocol"]["methods"]:
            if method == "original_scalar":
                selected, diagnostics = scalar_graph_maps(features, args.device)
                field_specs = concat
            else:
                field_specs, diagnostics = graph_maps(
                    features, sources[0].net.group, method, args.device
                )
                selected = field_specs
            item["matching_diagnostics"][method] = diagnostics
            write_path = args.output_dir / f"{pair}__{method}__maps.pt"
            torch.save(selected, write_path)
            for depth in args.shared_depths:
                model = make(sources, field_specs, selected, method, depth)
                prediction, _ = predict(model, data.validation, args.device)
                error = (prediction - target).abs().mean(0)
                relative = error / source_mae
                symmetry_result = symmetry(model, data.probe, args.device)
                output_rms = prediction.square().mean(0).sqrt().clamp_min(1e-12)
                symmetry_result["max_error_divided_by_output_rms"] = float(
                    (
                        torch.tensor(symmetry_result["per_task_max_absolute_error"]) / output_rms
                    ).max()
                )
                if method != "original_scalar":
                    # Projection adapter must agree with the separately implemented
                    # compact wrapped graph for these exact whole-field maps.
                    compact = GraphZipitModel(sources, field_specs, depth).eval()
                    a, _ = predict(model, [data.probe], args.device)
                    b, _ = predict(compact, [data.probe], args.device)
                    rms = float((a - b).square().mean().sqrt())
                    reference_rms = float(b.square().mean().sqrt())
                    assert rms <= 1e-3 + 1e-4 * reference_rms, (
                        pair,
                        method,
                        depth,
                        rms,
                        reference_rms,
                    )
                    del compact
                key = f"{method}__depth{depth}"
                result = {
                    "mae": error.tolist(),
                    "mae_ratio_to_specialists": relative.tolist(),
                    "mean_mae_ratio": float(relative.mean()),
                    "symmetry": symmetry_result,
                    "source_parameters_retained": sum(p.numel() for p in model.parameters()),
                }
                item["variants"][key] = result
                arrays[f"{pair}__{key}"] = prediction.numpy()
                lines.append(
                    f"| {pair} | {method} | {depth} | {error[0]:.6f} | {error[1]:.6f} | {relative.mean():.3f} | {symmetry_result['max_absolute_error']:.3g} |"
                )
                (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
                (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
                np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
                print(pair, key, json.dumps(result), flush=True)
                del model
        del features, baseline
    (args.output_dir / "complete.json").write_text(
        json.dumps({"pairs": len(PAIRS), "test_evaluated": False}) + "\n"
    )


def run_orientation_probe(args):
    """Compare regular-field and coset compression using the saved scalar control."""
    from coordinate_maps import OrientationProjection
    from matching import orientation_graph_maps
    from checks import check_orientation

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_orientation()
    torch.set_num_threads(8)
    parent = json.loads((args.parent_run / "summary.json").read_text())
    if not (args.parent_run / "complete.json").exists():
        raise ValueError("The reference comparison must be complete")
    if not set(args.shared_depths) <= set(parent["protocol"]["shared_depths"]):
        raise ValueError("Requested depths must be present in the reference comparison")
    models, _, checkpoints, splits = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Source checkpoint changed: {task}")
    with np.load(args.parent_run / "indices.npz") as indices:
        train, validation = indices["calibration"].copy(), indices["validation"].copy()
    assert len(train) and len(validation) and not np.intersect1d(train, validation).size
    assert np.isin(train, splits["train"]).all() and np.isin(validation, splits["val"]).all()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_summary_sha256": file_hash(args.parent_run / "summary.json"),
            "parent_predictions_sha256": file_hash(args.parent_run / "predictions.npz"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": {t: file_hash(p) for t, p in checkpoints.items()},
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n)
                for n in (
                    "run.py",
                    "matching.py",
                    "coordinate_maps.py",
                    "multitask_model.py",
                    "checks.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "shared_depths": args.shared_depths,
            "methods": ["orientation_shared", "orientation_perfield"],
            "selection": "Minimize mean relative reconstruction MSE on training activations over all nonidentity order-two q. Shared uses one q across all source fields; perfield selects q independently per source field. Pairings are tied across all residual/middle nodes and selected separately at each FFN-hidden node.",
            "scope": "Raw linear coset averaging M and copy U around intact source operations. All 32 residual fields retained with 12 coordinates each, versus 16 regular fields with 24 coordinates. Same half-scalar budget at FFN-hidden interfaces. No cross-source mixing, compact execution, parameter savings, or knowledge-transfer claim.",
            "source_operations": "Both source attention, normalization, positional operations and property heads retained. No source operation is reparameterized to 12 frames.",
            "evaluation": parent["protocol"]["evaluation"],
            "reference_methods": parent["protocol"]["methods"],
            "reference_policy": "Saved reference predictions and metrics at identical indices/depths. Independent output recomputed and checked against saved predictions. Reference methods are not rerun or rematched.",
            "synthetic_map_checks_passed": True,
            "target_labels_used_for_selection": False,
            "parameter_fitting": False,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# Equivariant orientation compression",
        "",
        report["protocol"]["scope"],
        "",
        report["protocol"]["selection"],
        "",
        "Saved scalar/whole-field controls are reused from the parent comparison. Prefix rows use exactly the same interfaces. Additional rows isolate input, middle and hidden projections or residual/hidden streams.",
        "",
        "| Pair | Method / intervention | Prefix blocks | Task A MAE | Task B MAE | Mean / specialist | Max rotation error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    arrays, started = {}, time.perf_counter()
    with np.load(args.parent_run / "predictions.npz") as saved:
        for first, second in PAIRS:
            pair, sources = f"{first}_{second}", [models[first], models[second]]
            columns = [TASKS.index(t) for t in (first, second)]
            group = sources[0].net.group
            features = collect_graph(sources, data.calibration, args.device)
            concat, _ = graph_maps(features, group, "concatenation", "cpu")
            baseline = ProjectionDiagnosticModel(sources, concat).eval()
            reference, truth = predict(baseline, data.validation, args.device)
            target = truth[:, columns]
            np.testing.assert_allclose(
                reference.numpy(), saved[f"{pair}__independent"], atol=1e-4, rtol=1e-5
            )
            np.testing.assert_array_equal(target.numpy(), saved[f"{pair}__truth"])
            source_mae = (reference - target).abs().mean(0)
            item = {
                "tasks": [first, second],
                "specialist_mae": source_mae.tolist(),
                "variants": {},
                "matching_diagnostics": {},
            }
            report["pairs"][pair] = item
            arrays[f"{pair}__truth"], arrays[f"{pair}__independent"] = (
                target.numpy(),
                reference.numpy(),
            )
            lines.append(
                f"| {pair} | independent | 0 | {source_mae[0]:.6f} | {source_mae[1]:.6f} | 1.000 | - |"
            )
            for method in parent["protocol"]["methods"]:
                for depth in args.shared_depths:
                    key = f"{method}__depth{depth}"
                    value = copy.deepcopy(parent["pairs"][pair]["variants"][key])
                    value.update({"origin": "saved_parent", "prefix_blocks": depth})
                    item["variants"][key] = value
                    arrays[f"{pair}__{key}"] = saved[f"{pair}__{key}"]
                    lines.append(
                        f"| {pair} | {method} (saved) | {depth} | {value['mae'][0]:.6f} | {value['mae'][1]:.6f} | {value['mean_mae_ratio']:.3f} | {value['symmetry']['max_absolute_error']:.3g} |"
                    )
            depth = len(sources[0].net.layers)
            residuals = ["residual/0"] + [
                n for i in range(depth) for n in (f"middle/{i}", f"residual/{i+1}")
            ]
            hidden = [f"hidden/{i}" for i in range(depth)]
            variants = []
            for prefix in args.shared_depths:
                nodes = ["residual/0"] + [
                    n
                    for i in range(prefix)
                    for n in (f"middle/{i}", f"hidden/{i}", f"residual/{i+1}")
                ]
                variants.append((f"depth{prefix}", prefix, nodes))
            variants.extend(
                [
                    ("input_only", 0, ["residual/0"]),
                    ("middle0_only", 1, ["middle/0"]),
                    ("hidden0_only", 1, ["hidden/0"]),
                    ("residual_only", depth, residuals),
                    ("hidden_only", depth, hidden),
                ]
            )
            for mode in ("shared", "perfield"):
                method = f"orientation_{mode}"
                specs, diagnostics = orientation_graph_maps(features, group, mode)
                item["matching_diagnostics"][method] = diagnostics
                torch.save(specs, args.output_dir / f"{pair}__{method}__maps.pt")
                model = ProjectionDiagnosticModel(sources, concat).eval()
                for name, spec in specs.items():
                    model.maps[name.replace("/", "_")] = OrientationProjection(
                        group, spec["source_fields"], spec["phases"]
                    )
                for label, prefix, enabled in variants:
                    model.enabled, model.statistics = set(enabled), {}
                    prediction, _ = predict(model, data.validation, args.device)
                    if not torch.isfinite(prediction).all():
                        raise RuntimeError(f"Nonfinite predictions: {pair}/{method}/{label}")
                    error = (prediction - target).abs().mean(0)
                    relative = error / source_mae
                    reconstruction = {
                        n: {
                            "elements": int(count),
                            "relative_rms_error": math.sqrt(mse / max(energy, 1e-30)),
                        }
                        for n, (count, total, energy, mse) in model.statistics.items()
                    }
                    rotation = symmetry(model, data.probe, args.device, atol=2e-3, rtol=2e-5)
                    output_rms = prediction.square().mean(0).sqrt().clamp_min(1e-12)
                    rotation["max_error_divided_by_output_rms"] = float(
                        (torch.tensor(rotation["per_task_max_absolute_error"]) / output_rms).max()
                    )
                    if not rotation["within_tolerance"]:
                        raise RuntimeError(
                            f"Orientation projection violates rotation check: {pair}/{method}/{label}: {rotation}"
                        )
                    value = {
                        "origin": "new_evaluation",
                        "prefix_blocks": prefix,
                        "projected_nodes": enabled,
                        "mae": error.tolist(),
                        "mae_ratio_to_specialists": relative.tolist(),
                        "mean_mae_ratio": float(relative.mean()),
                        "symmetry": rotation,
                        "reconstruction": reconstruction,
                        "compressed_scalar_widths": {
                            n: model.maps[n.replace("/", "_")].output_channels for n in enabled
                        },
                        "source_parameters_retained": sum(p.numel() for p in model.parameters()),
                    }
                    key = f"{method}__{label}"
                    item["variants"][key] = value
                    arrays[f"{pair}__{key}"] = prediction.numpy()
                    lines.append(
                        f"| {pair} | {method} / {label} | {prefix} | {error[0]:.6f} | {error[1]:.6f} | {relative.mean():.3f} | {rotation['max_absolute_error']:.3g} |"
                    )
                    report["elapsed_seconds"] = time.perf_counter() - started
                    (args.output_dir / "summary.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
                    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
                    print(
                        pair,
                        key,
                        json.dumps({k: v for k, v in value.items() if k != "reconstruction"}),
                        flush=True,
                    )
                del model
            del features, baseline
    (args.output_dir / "complete.json").write_text(
        json.dumps(
            {
                "pairs": len(PAIRS),
                "test_evaluated": False,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        + "\n"
    )


def run_subspace_probe(args):
    """Isolate representation choice at the first post-attention residual."""
    from matching import equivariant_pca_maps, coset_subspace_maps, scalar_zipit_path
    from coordinate_maps import LinearProjection, projection_checks
    from checks import check_subspace

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_subspace()
    torch.set_num_threads(8)
    parent = json.loads((args.parent_run / "summary.json").read_text())
    if not (args.parent_run / "complete.json").exists():
        raise ValueError("The reference run must be complete")
    models, _, checkpoints, splits = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Changed source checkpoint: {task}")
    with np.load(args.parent_run / "indices.npz") as saved:
        train, validation = saved["calibration"].copy(), saved["validation"].copy()
    assert len(train) and len(validation) and not np.intersect1d(train, validation).size
    assert np.isin(train, splits["train"]).all() and np.isin(validation, splits["val"]).all()
    group = models["alpha"].net.group
    source_width = models["alpha"].net.hidden_dim
    if any(rank % group.G or not source_width <= rank < 2 * source_width for rank in args.widths):
        raise ValueError(
            "Comparison budgets must be whole regular-field widths between one and two source widths"
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    node = "middle/0"
    equivariant = {"phaseblind", "groupaware", "coset", "regular_pca", "equivariant_pca"}
    methods = [
        "original_scalar",
        "phaseblind",
        "groupaware",
        "coset",
        "regular_pca",
        "equivariant_pca",
        "unconstrained_pca",
    ]
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_summary_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": {t: file_hash(p) for t, p in checkpoints.items()},
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n)
                for n in (
                    "run.py",
                    "matching.py",
                    "coordinate_maps.py",
                    "multitask_model.py",
                    "checks.py",
                    "matcher_audit.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "node": node,
            "scalar_budgets": args.widths,
            "methods": methods,
            "scope": "One UM intervention at the first post-attention residual. All other source computations, 24-frame normalizations/attention, readouts and weights remain intact. No compact execution or parameter savings claimed.",
            "selection": "Every method is selected locally from the same natural-source training activations at middle/0. No tied multi-layer statistics. All widths predeclared; all reported.",
            "pca_objective": "Raw uncentered second moment, with no source/field standardization or affine centering. Equivariant PCA optimizes retained energy under exact rank and complete irreducible-copy constraints. The regular-PCA control fixes multiplicities to those of rank/G regular fields. Unconstrained PCA is a reconstruction reference with no symmetry restriction. Raw energy can favor larger-scale source activations; per-source errors are also reported.",
            "coset_objective": "Choose each field's order-two pairing by raw training reconstruction MSE; compress the least costly fields until the scalar budget is reached. Other fields retain all 24 coordinates. This is local partial coset selection, not the earlier all-node tied map.",
            "zipit_policy": "alpha=.3 beta=1; single nested 2C->C path per matcher, truncated at each requested width. Original scalar uses unchanged official function and epsilon-normalized coefficients. Whole-field controls use existing matcher with identity/all right alignments.",
            "output_action": "PCA output action is induced from its invariant retained subspace: rho_star(g)=M rho_oplus(g) U. The wrapper copies/decodes to original source coordinates before existing nonlinear operations; no claim that dense compressed-space nonlinearities are already implemented.",
            "evaluation": parent["protocol"]["evaluation"],
            "synthetic_checks_passed": True,
            "target_labels_used_for_map_selection": False,
            "gradient_optimization": False,
            "source_weight_fitting": False,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# First post-attention residual: equivariant subspace compression",
        "",
        report["protocol"]["scope"],
        "",
        report["protocol"]["selection"],
        "",
        report["protocol"]["pca_objective"],
        "",
        "| Pair | Method | Scalar width | Task A MAE | Task B MAE | Mean / specialist | Train relative RMS | Validation relative RMS | Max rotation error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arrays, started = {}, time.perf_counter()

    def persist():
        report["elapsed_seconds"] = time.perf_counter() - started
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        np.savez_compressed(args.output_dir / "predictions.npz", **arrays)

    with np.load(args.parent_run / "predictions.npz") as saved:
        for first, second in PAIRS:
            pair, sources = f"{first}_{second}", [models[first], models[second]]
            columns = [TASKS.index(t) for t in (first, second)]
            features = collect_graph(sources, data.calibration, args.device)
            left, right = features[0][node], features[1][node]
            concat, _ = graph_maps(features, group, "concatenation", "cpu")
            model = ProjectionDiagnosticModel(sources, concat).eval()
            reference, truth = predict(model, data.validation, args.device)
            target = truth[:, columns]
            np.testing.assert_allclose(
                reference.numpy(), saved[f"{pair}__independent"], atol=1e-4, rtol=1e-5
            )
            np.testing.assert_array_equal(target.numpy(), saved[f"{pair}__truth"])
            source_mae = (reference - target).abs().mean(0)
            info = {
                "tasks": [first, second],
                "specialist_mae": source_mae.tolist(),
                "matching_diagnostics": {},
                "variants": {},
            }
            report["pairs"][pair] = info
            arrays[f"{pair}__truth"], arrays[f"{pair}__independent"] = (
                target.numpy(),
                reference.numpy(),
            )
            lines.append(
                f"| {pair} | independent | {2*source_width} | {source_mae[0]:.6f} | {source_mae[1]:.6f} | 1.000 | 0 | 0 | - |"
            )
            selected, pca_info = equivariant_pca_maps(left, right, group, args.widths)
            info["matching_diagnostics"].update(pca_info)
            selected["coset"], info["matching_diagnostics"]["coset"] = coset_subspace_maps(
                left, right, group, args.widths
            )
            selected["original_scalar"], info["matching_diagnostics"]["original_scalar"] = (
                scalar_zipit_path(left, right, args.widths)
            )
            scores = correlations(left, right, group, "cpu", combined=True)
            for method in ("phaseblind", "groupaware"):
                table = scores.copy()
                if method == "phaseblind":
                    table[:] = -np.inf
                    from matching import identity_element

                    table[identity_element(group)] = scores[identity_element(group)]
                _, matching = zip_clusters(
                    table,
                    group,
                    alpha=0.3,
                    beta=1.0,
                    target_widths=[rank // group.G for rank in args.widths],
                )
                selected[method] = {}
                info["matching_diagnostics"][method] = matching
                for rank in args.widths:
                    fmap = FieldMap(
                        group, left.shape[-1], matching["snapshots"][rank // group.G]["clusters"]
                    )
                    identity = torch.eye(2 * source_width)
                    m = fmap.merge(*identity.split(source_width, -1)).T
                    u = torch.cat(fmap.unmerge(torch.eye(rank)), -1).T
                    selected[method][rank] = {"merge": m, "unmerge": u}
            joint = torch.cat((left.flatten(1), right.flatten(1)), -1).double()
            eigenvalues, vectors = torch.linalg.eigh(joint.T @ joint / len(joint))
            selected["unconstrained_pca"] = {}
            for rank in args.widths:
                q = vectors[:, -rank:]
                selected["unconstrained_pca"][rank] = {"merge": q.T, "unmerge": q}
            torch.save({"node": node, "maps": selected}, args.output_dir / f"{pair}__maps.pt")
            torch.save(
                {"left": left, "right": right},
                args.output_dir / f"{pair}__calibration_activations.pt",
            )
            # A full-rank orthogonal map must preserve the independent sources.
            full, _ = equivariant_pca_maps(left, right, group, [2 * source_width])
            identity_spec = full["equivariant_pca"][2 * source_width]
            model.maps["middle_0"] = LinearProjection(**identity_spec)
            model.enabled = {node}
            actual, _ = predict(model, [data.probe], args.device)
            expected = reference[: actual.shape[0]]
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
            info["full_rank_control"] = {
                "passed": True,
                "max_prediction_error": float((actual - expected).abs().max()),
            }
            print(
                pair,
                "maps_ready",
                {method: list(by_width) for method, by_width in selected.items()},
                flush=True,
            )
            for method in methods:
                for rank in args.widths:
                    spec = selected[method][rank]
                    mapping = LinearProjection(**spec)
                    algebra = projection_checks(mapping.merge_matrix, mapping.unmerge_matrix, group)
                    if (
                        algebra["mu_identity_max_error"] > 2e-5
                        or algebra["projector_idempotence_max_error"] > 2e-5
                    ):
                        raise RuntimeError(
                            f"M/U rank or projector failure: {pair}/{method}/{rank}: {algebra}"
                        )
                    if method in equivariant and algebra["group_commutator_max_error"] > 2e-6:
                        raise RuntimeError(
                            f"Subspace not group invariant: {pair}/{method}/{rank}: {algebra}"
                        )
                    values = [x.flatten(1).to(args.device) for x in (left, right)]
                    mapping.to(args.device)
                    with torch.inference_mode():
                        rebuilt = mapping.project(*values)
                        per_source_train = [
                            float(
                                (x - y).double().square().sum()
                                / x.double().square().sum().clamp_min(1e-30)
                            )
                            for x, y in zip(values, rebuilt)
                        ]
                        training_relative = math.sqrt(
                            float(
                                sum(
                                    (x - y).double().square().sum() for x, y in zip(values, rebuilt)
                                )
                                / sum(x.double().square().sum() for x in values).clamp_min(1e-30)
                            )
                        )
                    model.maps["middle_0"] = mapping.cpu()
                    model.statistics = {}
                    prediction, _ = predict(model, data.validation, args.device)
                    if not torch.isfinite(prediction).all():
                        raise RuntimeError(f"Nonfinite output: {pair}/{method}/{rank}")
                    reconstruction = {
                        n: {
                            "elements": int(count),
                            "relative_rms_error": math.sqrt(mse / max(energy, 1e-30)),
                        }
                        for n, (count, total, energy, mse) in model.statistics.items()
                    }
                    validation_relative = math.sqrt(
                        sum(v[3] for v in model.statistics.values())
                        / max(sum(v[2] for v in model.statistics.values()), 1e-30)
                    )
                    rotation = symmetry(model, data.probe, args.device, atol=2e-3, rtol=2e-5)
                    rms = prediction.square().mean(0).sqrt().clamp_min(1e-12)
                    rotation["max_error_divided_by_output_rms"] = float(
                        (torch.tensor(rotation["per_task_max_absolute_error"]) / rms).max()
                    )
                    if method in equivariant and not rotation["within_tolerance"]:
                        raise RuntimeError(
                            f"Model rotation failure: {pair}/{method}/{rank}: {rotation}"
                        )
                    error = (prediction - target).abs().mean(0)
                    result = {
                        "scalar_width": rank,
                        "projected_nodes": [node],
                        "mae": error.tolist(),
                        "mae_ratio_to_specialists": (error / source_mae).tolist(),
                        "mean_mae_ratio": float((error / source_mae).mean()),
                        "training_relative_rms_error": training_relative,
                        "per_source_training_relative_rms_error": [
                            math.sqrt(v) for v in per_source_train
                        ],
                        "validation_relative_rms_error": validation_relative,
                        "validation_reconstruction": reconstruction,
                        "map_checks": algebra,
                        "symmetry": rotation,
                        "source_parameters_retained": sum(p.numel() for p in model.parameters()),
                    }
                    key = f"{method}__width{rank}"
                    info["variants"][key] = result
                    arrays[f"{pair}__{key}"] = prediction.numpy()
                    lines.append(
                        f"| {pair} | {method} | {rank} | {error[0]:.6f} | {error[1]:.6f} | {result['mean_mae_ratio']:.3f} | {training_relative:.5f} | {validation_relative:.5f} | {rotation['max_absolute_error']:.3g} |"
                    )
                    persist()
                    print(
                        pair,
                        key,
                        json.dumps(
                            {
                                k: v
                                for k, v in result.items()
                                if k not in ("map_checks", "validation_reconstruction")
                            }
                        ),
                        flush=True,
                    )
                    del values, rebuilt
            del features, model, selected, full
    (args.output_dir / "complete.json").write_text(
        json.dumps(
            {
                "pairs": len(PAIRS),
                "variants": len(PAIRS) * len(methods) * len(args.widths),
                "test_evaluated": False,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        + "\n"
    )


def run_subspace_block(args):
    """Test local equivariant PCA maps separately and jointly in block zero."""
    from matching import equivariant_pca_maps
    from coordinate_maps import LinearProjection, projection_checks
    from checks import check_subspace_block

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_subspace_block()
    torch.set_num_threads(8)
    parent = json.loads((args.parent_run / "summary.json").read_text())
    if not (args.parent_run / "complete.json").exists() or parent["protocol"]["node"] != "middle/0":
        raise ValueError("A completed first post-attention subspace run is required")
    if not set(args.widths) <= set(parent["protocol"]["scalar_budgets"]):
        raise ValueError("Budgets must be present in the parent comparison")
    models, _, checkpoints, splits = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Changed source checkpoint: {task}")
    with np.load(args.parent_run / "indices.npz") as saved:
        train, validation = saved["calibration"].copy(), saved["validation"].copy()
    assert len(train) and len(validation) and not np.intersect1d(train, validation).size
    assert np.isin(train, splits["train"]).all() and np.isin(validation, splits["val"]).all()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=validation)
    data = prepare_data(models["alpha"], validation, train)
    group = models["alpha"].net.group
    nodes = {
        "residual/0": "residual/0",
        "middle/0": "middle/0",
        "hidden/0": "prehidden/0",
        "posthidden/0": "hidden/0",
        "residual/1": "residual/1",
    }
    profiles = {
        "single_input": ["residual/0"],
        "single_middle": ["middle/0"],
        "single_hidden_pre": ["hidden/0"],
        "single_hidden_post": ["posthidden/0"],
        "single_output": ["residual/1"],
        "input_middle": ["residual/0", "middle/0"],
        "input_middle_hidden_pre": ["residual/0", "middle/0", "hidden/0"],
        "residual_boundaries": ["residual/0", "middle/0", "residual/1"],
        "full_pre": ["residual/0", "middle/0", "hidden/0", "residual/1"],
        "full_post": ["residual/0", "middle/0", "posthidden/0", "residual/1"],
    }
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_summary_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": {t: file_hash(p) for t, p in checkpoints.items()},
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n)
                for n in (
                    "run.py",
                    "matching.py",
                    "coordinate_maps.py",
                    "multitask_model.py",
                    "checks.py",
                )
            },
            "calibration_examples": len(train),
            "validation_examples": len(validation),
            "residual_scalar_budgets": args.widths,
            "hidden_scalar_budgets": "Same retained fraction as residuals: 2688/2304/1536 from 3072 for the pilot model",
            "node_to_source_feature": nodes,
            "profiles": profiles,
            "method": "Flexible equivariant PCA with M=Q.T, U=Q and complete irreducible-copy rank allocation",
            "selection": "Separate maps fitted at exact natural-source interfaces using only training activations; raw uncentered second moments, no scaling or affine corrections. Pre-GELU and post-GELU maps are fitted separately. Middle/0 maps are reused exactly from the parent run. All maps are held fixed in joint profiles; no sequential adaptation or decoder refinement.",
            "scope": "Only first-block interfaces change. Existing source attention, normalization, positional operations, later blocks and readouts remain intact. Each projection decodes into source coordinates before those operations; compressed representations may differ by interface. No compact execution, native nonlinear adapter or parameter-saving claim.",
            "controls": "Disabled projections reproduce saved independent outputs; joint full-rank identity projections reproduce source outputs; single_middle reproduces saved parent predictions at every width; all actual maps and all 90 projected variants enforce group checks.",
            "evaluation": parent["protocol"]["evaluation"],
            "synthetic_block_controls_passed": True,
            "target_labels_used_for_map_selection": False,
            "gradient_optimization": False,
            "source_weight_fitting": False,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# First transformer block: equivariant PCA",
        "",
        report["protocol"]["scope"],
        "",
        report["protocol"]["selection"],
        "",
        "Residual widths 672/576/384 retain 87.5%/75%/50% of source coordinates. FFN-hidden budgets retain the same fraction. Single rows are isolated interventions; joint rows use the same fixed maps.",
        "",
        "| Pair | Residual width | Profile | Task A MAE | Task B MAE | Mean / specialist | Max local reconstruction RMS | Max rotation error |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    arrays, started = {}, time.perf_counter()

    def persist():
        report["elapsed_seconds"] = time.perf_counter() - started
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        np.savez_compressed(args.output_dir / "predictions.npz", **arrays)

    with np.load(args.parent_run / "predictions.npz") as saved:
        for first, second in PAIRS:
            pair, sources = f"{first}_{second}", [models[first], models[second]]
            columns = [TASKS.index(t) for t in (first, second)]
            features = collect_graph(sources, data.calibration, args.device, preactivations=True)
            concat, _ = graph_maps(features, group, "concatenation", "cpu")
            model = ProjectionDiagnosticModel(sources, concat).eval()
            reference, truth = predict(model, data.validation, args.device)
            target = truth[:, columns]
            np.testing.assert_allclose(
                reference.numpy(), saved[f"{pair}__independent"], atol=1e-4, rtol=1e-5
            )
            np.testing.assert_array_equal(target.numpy(), saved[f"{pair}__truth"])
            source_mae = (reference - target).abs().mean(0)
            info = {
                "tasks": [first, second],
                "specialist_mae": source_mae.tolist(),
                "maps": {},
                "variants": {},
            }
            report["pairs"][pair] = info
            arrays[f"{pair}__independent"], arrays[f"{pair}__truth"] = (
                reference.numpy(),
                target.numpy(),
            )
            lines.append(
                f"| {pair} | 768 | independent | {source_mae[0]:.6f} | {source_mae[1]:.6f} | 1.000 | 0 | - |"
            )
            parent_maps_path = args.parent_run / f"{pair}__maps.pt"
            parent_maps = torch.load(
                parent_maps_path, map_location="cpu", weights_only=False, mmap=True
            )["maps"]["equivariant_pca"]
            info["parent_maps_sha256"] = file_hash(parent_maps_path)
            selected = {}
            residual_fields = features[0]["residual/0"].shape[-1]
            for node, feature in nodes.items():
                source_values = [f[feature] for f in features]
                fields = source_values[0].shape[-1]
                budgets = {rank: rank * fields // residual_fields for rank in args.widths}
                assert all(rank * fields % residual_fields == 0 for rank in args.widths)
                if node == "middle/0":
                    by_width = {rank: parent_maps[rank] for rank in args.widths}
                    fitting = parent["pairs"][pair]["matching_diagnostics"]["equivariant_pca"]
                else:
                    maps, fitting = equivariant_pca_maps(
                        *source_values, group, list(budgets.values()), regular_control=False
                    )
                    by_width = {
                        rank: maps["equivariant_pca"][budget] for rank, budget in budgets.items()
                    }
                selected[node] = by_width
                info["maps"][node] = {
                    "feature": feature,
                    "source_scalar_width": 2 * group.G * fields,
                    "budgets": budgets,
                    "fitting": fitting,
                    "checks": {},
                    "natural_training_reconstruction": {},
                }
                for rank, spec in by_width.items():
                    mapping = LinearProjection(**spec)
                    checks = projection_checks(mapping.merge_matrix, mapping.unmerge_matrix, group)
                    if (
                        checks["mu_identity_max_error"] > 2e-5
                        or checks["projector_idempotence_max_error"] > 2e-5
                        or checks["group_commutator_max_error"] > 2e-6
                    ):
                        raise RuntimeError(f"Invalid map: {pair}/{node}/{rank}: {checks}")
                    info["maps"][node]["checks"][rank] = checks
                    with torch.inference_mode():
                        mapping.to(args.device)
                        values = [v.flatten(1).to(args.device) for v in source_values]
                        decoded = mapping.project(*values)
                        local = [
                            float(
                                (
                                    (a - b).double().square().sum()
                                    / a.double().square().sum().clamp_min(1e-30)
                                ).sqrt()
                            )
                            for a, b in zip(values, decoded)
                        ]
                    info["maps"][node]["natural_training_reconstruction"][rank] = local
                    del mapping, values, decoded
                identity = torch.eye(2 * group.G * fields)
                model.maps[node.replace("/", "_")] = LinearProjection(identity, identity)
                print(pair, "node_maps_ready", node, budgets, flush=True)
                persist()
            torch.save(
                {"maps": selected, "node_to_source_feature": nodes},
                args.output_dir / f"{pair}__maps.pt",
            )
            model.enabled = set(nodes)
            actual, _ = predict(model, [data.probe], args.device)
            expected = reference[: len(actual)]
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
            info["full_rank_joint_control"] = {
                "passed": True,
                "max_prediction_error": float((actual - expected).abs().max()),
            }
            for rank in args.widths:
                for node, by_width in selected.items():
                    model.maps[node.replace("/", "_")] = LinearProjection(**by_width[rank])
                for profile, enabled in profiles.items():
                    model.enabled, model.statistics = set(enabled), {}
                    prediction, _ = predict(model, data.validation, args.device)
                    if not torch.isfinite(prediction).all():
                        raise RuntimeError(f"Nonfinite outputs: {pair}/{rank}/{profile}")
                    expected_keys = {f"{node}/source{i}" for node in enabled for i in (0, 1)}
                    if set(model.statistics) != expected_keys:
                        raise RuntimeError(f"Wrong projection points: {pair}/{rank}/{profile}")
                    reconstruction = {
                        node: {
                            "elements": int(count),
                            "relative_rms_error": math.sqrt(mse / max(energy, 1e-30)),
                        }
                        for node, (count, total, energy, mse) in model.statistics.items()
                    }
                    rotation = symmetry(model, data.probe, args.device, atol=2e-3, rtol=2e-5)
                    output_rms = prediction.square().mean(0).sqrt().clamp_min(1e-12)
                    rotation["max_error_divided_by_output_rms"] = float(
                        (torch.tensor(rotation["per_task_max_absolute_error"]) / output_rms).max()
                    )
                    if not rotation["within_tolerance"]:
                        raise RuntimeError(
                            f"Group check failed: {pair}/{rank}/{profile}: {rotation}"
                        )
                    controls = {}
                    if profile == "single_middle":
                        baseline = torch.from_numpy(saved[f"{pair}__equivariant_pca__width{rank}"])
                        torch.testing.assert_close(prediction, baseline, atol=2e-4, rtol=2e-5)
                        controls["parent_prediction_max_error"] = float(
                            (prediction - baseline).abs().max()
                        )
                    error = (prediction - target).abs().mean(0)
                    result = {
                        "residual_width": rank,
                        "profile": profile,
                        "projected_nodes": enabled,
                        "scalar_widths": {
                            node: model.maps[node.replace("/", "_")].output_channels
                            for node in enabled
                        },
                        "mae": error.tolist(),
                        "mae_ratio_to_specialists": (error / source_mae).tolist(),
                        "mean_mae_ratio": float((error / source_mae).mean()),
                        "mae_vs_source_predictions": (prediction - reference)
                        .abs()
                        .mean(0)
                        .tolist(),
                        "validation_reconstruction": reconstruction,
                        "symmetry": rotation,
                        "controls": controls,
                        "source_parameters_retained": sum(p.numel() for p in model.parameters()),
                    }
                    key = f"width{rank}__{profile}"
                    info["variants"][key] = result
                    arrays[f"{pair}__{key}"] = prediction.numpy()
                    max_local = max(v["relative_rms_error"] for v in reconstruction.values())
                    lines.append(
                        f"| {pair} | {rank} | {profile} | {error[0]:.6f} | {error[1]:.6f} | {result['mean_mae_ratio']:.3f} | {max_local:.5f} | {rotation['max_absolute_error']:.3g} |"
                    )
                    persist()
                    print(
                        pair,
                        key,
                        json.dumps(
                            {k: v for k, v in result.items() if k != "validation_reconstruction"}
                        ),
                        flush=True,
                    )
            del features, model, selected, parent_maps
    (args.output_dir / "complete.json").write_text(
        json.dumps(
            {
                "pairs": len(PAIRS),
                "variants": len(PAIRS) * len(args.widths) * len(profiles),
                "test_evaluated": False,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        + "\n"
    )


def run_shared_ffn(args):
    """Replace both first-block FFNs with one fitted equivariant FFN."""
    from shared_ffn import (
        SharedFFNModel,
        IrrepProjection,
        initialize_hidden,
        training_examples,
        fit_output,
        distill,
        resources,
    )
    from checks import check_shared_ffn

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_shared_ffn()
    torch.set_num_threads(8)
    if args.steps < 1 or args.holdout_examples < 1 or args.hidden_fields < 1:
        raise ValueError("Positive fitting steps, hidden fields and training holdout required")
    parent = json.loads((args.parent_run / "summary.json").read_text())
    if (
        not (args.parent_run / "complete.json").exists()
        or args.width not in parent["protocol"]["residual_scalar_budgets"]
    ):
        raise ValueError("A completed first-block reference at the requested width is required")
    models, _, checkpoints, splits = load_sources(parent["protocol"]["checkpoints"])
    for task, path in checkpoints.items():
        if file_hash(path) != parent["protocol"]["checkpoint_sha256"][task]:
            raise RuntimeError(f"Changed checkpoint: {task}")
    with np.load(args.parent_run / "indices.npz") as saved:
        train, validation = saved["calibration"].copy(), saved["validation"].copy()
    holdout = splits["train"][~np.isin(splits["train"], train)][: args.holdout_examples]
    assert len(holdout) == args.holdout_examples and not np.intersect1d(train, holdout).size
    assert not np.intersect1d(np.concatenate((train, holdout)), validation).size
    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez(
        args.output_dir / "indices.npz", fit=train, training_holdout=holdout, validation=validation
    )
    data = prepare_data(models["alpha"], validation, train)
    holdout_data = prepare_data(models["alpha"], validation[:8], holdout)
    report = {
        "protocol": {
            "parent_run": str(args.parent_run),
            "parent_summary_sha256": file_hash(args.parent_run / "summary.json"),
            "checkpoints": checkpoints,
            "checkpoint_sha256": {task: file_hash(path) for task, path in checkpoints.items()},
            "code_sha256": {
                name: file_hash(Path(__file__).parent / name)
                for name in (
                    "run.py",
                    "shared_ffn.py",
                    "multitask_model.py",
                    "coordinate_maps.py",
                    "matching.py",
                    "checks.py",
                )
            },
            "fit_molecules": len(train),
            "training_holdout_molecules": len(holdout),
            "validation_molecules": len(validation),
            "output_width": args.width,
            "regular_hidden_fields": args.hidden_fields,
            "regular_hidden_coordinates": 24 * args.hidden_fields,
            "teacher_reference": "Parent single_output: only the block-output PCA projection is enabled; both source FFNs are evaluated. Input/middle projections are absent, isolating replacement of the FFNs.",
            "candidate": "One regular-hidden equivariant FFN receives the concatenated source norm2 outputs and emits mixed-irrep compressed FFN updates. Add the projected residual and decode once to task suffixes. Both original first FFNs are physically deleted. Source attention, LayerNorms and later blocks remain.",
            "interface_storage": "Fixed PCA projection and its transposed decoder share compact multiplicity coefficients. No dense PCA matrices or deleted source FFNs are stored in the candidate checkpoint.",
            "initialization": "Regular-PCA source preactivation directions converted to canonical regular coordinates; merged first affine layer absorbed into one native group convolution.",
            "fitting": "Stage ridge: equivariant output least squares with fixed initialized hidden features, ridge=1e-5 times mean diagonal moment. Stage distilled: AdamW lr=.001 wd=1e-6, batch 128 atoms, clip=1, at most requested steps; assess training-only holdout every 50 steps, patience five assessments, retain best including ridge initialization.",
            "max_steps": args.steps,
            "fit_seed": args.fit_seed,
            "selection": "Raw projected FFN-update reconstruction, no task labels. Holdout molecules belong to the training split and were excluded from both interface-map fitting and FFN fitting. Validation MAE is reported only after selecting each candidate.",
            "cost": "Full-model parameters and unique buffer bytes include all fixed interface coefficients and Fourier constants. End-to-end latency uses both outputs together on the same first validation batch, 3 warmups and 30 timed repetitions.",
            "evaluation": parent["protocol"]["evaluation"],
            "source_weight_fitting": False,
            "shared_ffn_weight_fitting": True,
            "synthetic_checks_passed": True,
            "test_evaluated": False,
        },
        "pairs": {},
    }
    lines = [
        "# One shared equivariant FFN in transformer block zero",
        "",
        report["protocol"]["candidate"],
        "",
        report["protocol"]["teacher_reference"],
        "",
        report["protocol"]["fitting"],
        "",
        "| Pair | Model | Task A MAE | Task B MAE | Mean / specialist | Parameters | Parameters + buffers MiB | Two-task latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    arrays, started = {}, time.perf_counter()

    def persist():
        report["elapsed_seconds"] = time.perf_counter() - started
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        np.savez_compressed(args.output_dir / "predictions.npz", **arrays)

    with np.load(args.parent_run / "predictions.npz") as saved:
        for pair_index, (first, second) in enumerate(PAIRS):
            torch.manual_seed(args.fit_seed + pair_index)
            pair, sources = f"{first}_{second}", [models[first], models[second]]
            columns = [TASKS.index(task) for task in (first, second)]
            maps_path = args.parent_run / f"{pair}__maps.pt"
            maps = torch.load(maps_path, map_location="cpu", weights_only=False, mmap=True)["maps"]
            spec = maps["residual/1"][args.width]
            copies = parent["pairs"][pair]["maps"]["residual/1"]["fitting"]["equivariant_pca"][
                str(args.width)
            ]["copies_by_irrep"]
            source_fields = sources[0].net.hidden_dim // sources[0].net.group.G
            teacher = ProjectionDiagnosticModel(sources, {}).eval()
            teacher.maps["residual_1"] = IrrepProjection(
                teacher.group, source_fields, copies, spec["merge"]
            )
            teacher.enabled = {"residual/1"}
            teacher.record_statistics = False
            independent = MultiTaskModel(sources, sources[0], 0).eval()
            source_prediction, truth = predict(independent, data.validation, args.device)
            target = truth[:, columns]
            np.testing.assert_allclose(
                source_prediction.numpy(), saved[f"{pair}__independent"], atol=1e-4, rtol=1e-5
            )
            source_mae = (source_prediction - target).abs().mean(0)
            reference, _ = predict(teacher, data.validation, args.device)
            parent_prediction = torch.from_numpy(saved[f"{pair}__width{args.width}__single_output"])
            torch.testing.assert_close(reference, parent_prediction, atol=3e-4, rtol=3e-5)
            info = {
                "tasks": [first, second],
                "specialist_mae": source_mae.tolist(),
                "output_copies": copies,
                "parent_maps_sha256": file_hash(maps_path),
                "compact_reference_vs_parent_max_error": float(
                    (reference - parent_prediction).abs().max()
                ),
                "variants": {},
            }
            report["pairs"][pair] = info
            arrays[f"{pair}__truth"] = target.numpy()

            def evaluate(name, model, candidate=False):
                prediction, _ = predict(model, data.validation, args.device)
                rotation = symmetry(model, data.probe, args.device, atol=3e-3, rtol=3e-5)
                if not rotation["within_tolerance"]:
                    raise RuntimeError(f"Shared FFN symmetry failure: {pair}/{name}: {rotation}")
                error = (prediction - target).abs().mean(0)
                value = {
                    "mae": error.tolist(),
                    "mae_ratio_to_specialists": (error / source_mae).tolist(),
                    "mean_mae_ratio": float((error / source_mae).mean()),
                    "mae_vs_projected_teacher_predictions": (prediction - reference)
                    .abs()
                    .mean(0)
                    .tolist(),
                    "symmetry": rotation,
                    "resources": resources(model),
                    "latency": latency(model, data.validation[0], args.device, repeats=30),
                }
                if candidate:
                    assert all(
                        not hasattr(layers[0], name)
                        for layers in model.tails
                        for name in ("linear1", "linear2", "activation")
                    )
                    path = args.output_dir / f"{pair}__{name}.pt"
                    value["reload_max_prediction_error"] = save_checked(
                        model,
                        path,
                        {
                            "pair": pair,
                            "stage": name,
                            "output_width": args.width,
                            "fitting": "training activations only",
                        },
                        data.probe,
                        args.device,
                    )
                    value["checkpoint_bytes"] = path.stat().st_size
                    value["shared_ffn_parameters"] = sum(
                        p.numel() for p in model.shared_ffn.parameters()
                    )
                    value["source_first_ffns_present"] = False
                    value["parameter_reduction_vs_independent"] = (
                        1 - value["resources"]["parameters"] / resources(independent)["parameters"]
                    )
                    value["state_byte_reduction_vs_independent"] = (
                        1
                        - value["resources"]["parameter_and_buffer_bytes"]
                        / resources(independent)["parameter_and_buffer_bytes"]
                    )
                info["variants"][name] = value
                arrays[f"{pair}__{name}"] = prediction.numpy()
                lines.append(
                    f"| {pair} | {name} | {error[0]:.6f} | {error[1]:.6f} | {value['mean_mae_ratio']:.3f} | {value['resources']['parameters']} | {value['resources']['parameter_and_buffer_bytes']/2**20:.3f} | {value['latency']['milliseconds_per_two_task_batch']:.3f} |"
                )
                persist()
                print(pair, name, json.dumps(value), flush=True)

            evaluate("independent", independent)
            evaluate("projected_teacher", teacher)
            fit_features = collect_graph(
                sources, data.calibration, args.device, preactivations=True
            )
            holdout_features = collect_graph(
                sources, holdout_data.calibration, args.device, preactivations=True
            )
            student = SharedFFNModel(sources, copies, args.hidden_fields, spec["merge"]).eval()
            student.record_statistics = False
            initialize_hidden(student, sources, fit_features)
            fixed = {
                name: value.clone()
                for name, value in student.state_dict().items()
                if not name.startswith("shared_ffn.")
            }
            fit = training_examples(sources, fit_features, student.maps["residual_1"], args.device)
            held = training_examples(
                sources, holdout_features, student.maps["residual_1"], args.device
            )
            student.shared_ffn.to(args.device)
            fit_output(student.shared_ffn, *fit)
            student.cpu()
            evaluate("ridge", student, candidate=True)
            student.shared_ffn.to(args.device)
            info["distillation"] = distill(
                student.shared_ffn, fit, held, steps=args.steps, seed=args.fit_seed + pair_index
            )
            student.cpu()
            for name, original in fixed.items():
                if not torch.equal(student.state_dict()[name], original):
                    raise RuntimeError(
                        f"A source parameter or fixed interface changed: {pair}/{name}"
                    )
            evaluate("distilled", student, candidate=True)
            info["non_ffn_state_unchanged"] = True
            persist()
            del student, teacher, independent, fit_features, holdout_features, fit, held, maps
    (args.output_dir / "complete.json").write_text(
        json.dumps(
            {
                "pairs": len(PAIRS),
                "candidate_checkpoints": 2 * len(PAIRS),
                "test_evaluated": False,
                "elapsed_seconds": time.perf_counter() - started,
            }
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    comparison = commands.add_parser(
        "compare-zipit", help="Matched scalar/phase-blind/group-aware diagnostic"
    )
    comparison.add_argument("--output-dir", type=Path, required=True)
    comparison.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    comparison.add_argument("--calibration-examples", type=int, default=1024)
    comparison.add_argument("--validation-examples", type=int, default=2048)
    comparison.add_argument("--shared-depths", nargs="+", type=int, default=[1, 2, 3, 4])
    comparison.set_defaults(action=run_zipit_comparison)
    orientation = commands.add_parser(
        "orientation-probe",
        help="Compare equivariant coset compression against saved ZipIt controls",
    )
    orientation.add_argument("--output-dir", type=Path, required=True)
    orientation.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/zipit_comparison/job_28665156"
    )
    orientation.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    orientation.add_argument("--shared-depths", nargs="+", type=int, default=[1, 2, 3, 4])
    orientation.set_defaults(action=run_orientation_probe)
    subspace = commands.add_parser(
        "subspace-probe", help="Compare locally selected equivariant subspaces at middle/0"
    )
    subspace.add_argument("--output-dir", type=Path, required=True)
    subspace.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/zipit_comparison/job_28665156"
    )
    subspace.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    subspace.add_argument("--widths", nargs="+", type=int, default=[672, 576, 384])
    subspace.set_defaults(action=run_subspace_probe)
    subspace_block = commands.add_parser(
        "subspace-block", help="Test equivariant PCA separately and jointly across the first block"
    )
    subspace_block.add_argument("--output-dir", type=Path, required=True)
    subspace_block.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/subspace_diagnostics/job_28712699"
    )
    subspace_block.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    subspace_block.add_argument("--widths", nargs="+", type=int, default=[672, 576, 384])
    subspace_block.set_defaults(action=run_subspace_block)
    shared_ffn = commands.add_parser(
        "shared-ffn", help="Fit a single real equivariant FFN in block zero"
    )
    shared_ffn.add_argument("--output-dir", type=Path, required=True)
    shared_ffn.add_argument(
        "--parent-run",
        type=Path,
        default=ROOT / "results/qm9/subspace_block_diagnostics/job_28715427",
    )
    shared_ffn.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    shared_ffn.add_argument("--width", type=int, default=384)
    shared_ffn.add_argument("--hidden-fields", type=int, default=64)
    shared_ffn.add_argument("--steps", type=int, default=1000)
    shared_ffn.add_argument("--holdout-examples", type=int, default=256)
    shared_ffn.add_argument("--fit-seed", type=int, default=20261029)
    shared_ffn.set_defaults(action=run_shared_ffn)
    audit = commands.add_parser(
        "matcher-audit", help="Trace phase-disabled matching against official ZipIt"
    )
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    audit.add_argument("--calibration-examples", type=int, default=1024)
    audit.add_argument("--betas", type=float, nargs="+", default=[0.125, 1.0])
    audit.add_argument(
        "--nodes",
        nargs="+",
        default=[
            "residual/0",
            "middle/0",
            "prehidden/0",
            "hidden/0",
            "residual/1",
            "residual_tied",
        ],
    )

    def run_audit(args):
        from matcher_audit import run

        run(args)

    audit.set_defaults(action=run_audit)
    for name, wrapped, depths in [("merge", False, [1, 2, 4]), ("graph-merge", True, [1, 2, 3, 4])]:
        merge = commands.add_parser(
            name, help="Full graph wrapping" if wrapped else "Legacy aligned-native averaging"
        )
        merge.add_argument("--output-dir", type=Path, required=True)
        merge.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        merge.add_argument("--calibration-examples", type=int, default=1024)
        merge.add_argument("--validation-examples", type=int, default=0)
        merge.add_argument("--shared-depths", type=int, nargs="+", default=depths)
        merge.set_defaults(action=run_merge, graph_wrapped=wrapped)
    pair_probe = commands.add_parser(
        "pair-probe", help="Compress one field pair at one residual interface"
    )
    pair_probe.add_argument("--output-dir", type=Path, required=True)
    pair_probe.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    pair_probe.add_argument("--calibration-examples", type=int, default=1024)
    pair_probe.add_argument("--validation-examples", type=int, default=2048)
    pair_probe.add_argument("--nodes", nargs="+", default=["residual/0", "middle/1", "residual/4"])
    pair_probe.add_argument("--top-k", type=int, default=3)
    pair_probe.add_argument(
        "--modes", nargs="+", choices=("raw", "mean", "scale", "both"), default=["raw"]
    )
    pair_probe.set_defaults(action=run_pair_probe)
    input_probe = commands.add_parser(
        "input-probe",
        help="Separate atomic and positional compression and test mean/scale corrections",
    )
    input_probe.add_argument("--output-dir", type=Path, required=True)
    input_probe.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/single_pair_diagnostics/job_28433985"
    )
    input_probe.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    input_probe.set_defaults(action=run_input_probe)
    width_sweep = commands.add_parser(
        "width-sweep", help="Nested compression at the first residual interface"
    )
    width_sweep.add_argument("--output-dir", type=Path, required=True)
    width_sweep.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/input_diagnostics/job_28603731"
    )
    width_sweep.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    width_sweep.add_argument("--widths", type=int, nargs="+", default=[32, 31, 30, 28, 24, 16])
    width_sweep.set_defaults(action=run_width_sweep)
    block_probe = commands.add_parser(
        "block-probe",
        help="Extend corrected interface compression through the first Transformer block",
    )
    block_probe.add_argument("--output-dir", type=Path, required=True)
    block_probe.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/width_diagnostics/job_28619006"
    )
    block_probe.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    block_probe.add_argument("--widths", type=int, nargs="+", default=[28, 16])
    block_probe.set_defaults(action=run_block_probe)
    self_check = commands.add_parser(
        "self-check",
        help="Merge a trained checkpoint with an identical or exactly reparameterized copy",
    )
    self_check.add_argument("--output-dir", type=Path, required=True)
    self_check.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    self_check.add_argument("--calibration-examples", type=int, default=1024)
    self_check.add_argument("--validation-examples", type=int, default=2048)
    self_check.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    self_check.add_argument("--shared-depths", type=int, nargs="+", default=[1, 2, 3, 4])
    self_check.add_argument("--gauge-seed", type=int, default=29)
    self_check.set_defaults(action=run_self_check)
    diagnose = commands.add_parser("diagnose", help="Isolate graph compression at each interface")
    diagnose.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/graph_merging/job_28423865"
    )
    diagnose.add_argument("--output-dir", type=Path, required=True)
    diagnose.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    diagnose.add_argument("--validation-examples", type=int, default=2048)
    diagnose.add_argument("--mode", choices=("groupaware", "phaseblind"), default="groupaware")
    diagnose.set_defaults(action=run_diagnose)
    evaluate = commands.add_parser(
        "evaluate", help="Compare both original backbones and merges on both tasks"
    )
    evaluate.add_argument(
        "--parent-run", type=Path, default=ROOT / "results/qm9/multitask_merging/job_28414380"
    )
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    evaluate.set_defaults(action=run_evaluate)
    benchmark = commands.add_parser(
        "benchmark", help="Time one epoch and estimate training duration"
    )
    benchmark.add_argument("--config", type=Path, default=ROOT / "configs/qm9/pilot.yaml")
    benchmark.add_argument("--output-dir", type=Path, required=True)
    benchmark.add_argument("--epochs-to-estimate", type=int)
    benchmark.set_defaults(action=run_benchmark)
    check = commands.add_parser(
        "check", help="Run synthetic CPU checks without touching checkpoints"
    )
    check.add_argument(
        "scope",
        nargs="?",
        default="all",
        choices=(
            "all",
            "training",
            "coordinates",
            "merging",
            "multitask",
            "graph",
            "orientation",
            "subspace",
            "subspace-block",
            "shared-ffn",
        ),
    )
    args = parser.parse_args()
    if args.command == "check":
        from checks import run

        run(args.scope)
    else:
        args.action(args)


if __name__ == "__main__":
    main()
