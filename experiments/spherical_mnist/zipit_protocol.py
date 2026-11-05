#!/usr/bin/env python3
"""Audited raw ZipIt baseline: pinned official matcher and explicit BN reset.

The official graph runner does not support S2/SO3 convolutions or BatchNorm1d.
We reuse its matching function unchanged and verify the necessary adapters
against its layer handlers and reset procedure. No affine-corrected activation.
"""
import argparse
import ast
from contextlib import nullcontext
from functools import lru_cache
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from torch import nn
import numpy as np
from merging import (
    ROOT,
    Stage,
    FieldMap,
    MergedClassifier,
    build,
    stack,
    permute,
    collect,
    concatenation_spec,
    input_spec,
    map_spec,
    oracle_specs,
    compose,
    merged_normalization,
    load_experiment,
    evaluate,
    reference_forward,
    reference_agreement,
    save_bundle,
    load_bundle,
    adapter_checks,
    weight,
    fitted_field_specs,
    fitted_field_checks,
)
from data import prepare, project, rotations, digest
from common.runtime import write_json

OFFICIAL = ROOT / ".deps/ZipIt"
ZIPIT_REVISION = "1b6ca40ba7fa6203b3bb5511d404f756d3274372"


@lru_cache(None)
def official():
    git = ["git", "-C", str(OFFICIAL)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != ZIPIT_REVISION:
        raise RuntimeError("Official ZipIt checkout does not match the pinned revision")
    if subprocess.check_output(git + ["status", "--porcelain"], text=True):
        raise RuntimeError("Official ZipIt checkout has local modifications")
    # Load exact function ASTs without importing unrelated clustering/FFCV/CLIP
    # dependencies. No source rewriting and no local matcher implementation.
    wanted = {
        "matching_functions.py": {
            "remove_col",
            "compute_correlation",
            "add_bias_to_mats",
            "match_tensors_zipit",
        },
        "model_merger.py": {"handle_conv2d", "handle_linear", "handle_batchnorm2d"},
        "utils.py": {"get_device", "reset_bn_stats", "evaluate_logits_alltasks"},
    }
    namespace = {
        "torch": torch,
        "nn": nn,
        "tqdm": lambda x, *args, **kw: x,
        "autocast": nullcontext,
    }
    hashes = {}
    for filename, names in wanted.items():
        path = OFFICIAL / filename
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        assert {n.name for n in functions} == names
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        hashes[filename] = digest(path)
    return namespace, {
        "repository": "https://github.com/gstoica27/ZipIt",
        "revision": ZIPIT_REVISION,
        "source_sha256": hashes,
        "license": "MIT",
    }


POST_VARIANCE_FLOOR = 1e-7  # Upstream's correlation denominator floor.
PRE_CONSTANT_VARIANCE = 1e-12


def fallback_similarity(record):
    """Data-only fallback for poorly defined post-ReLU similarities.

    Preserve official scores for pairs whose post variances exceed its floor.
    Otherwise compare preactivations by Pearson correlation. If a preactivation
    is also constant, use 1 - E[(x-y)^2] / (E[x^2]+E[y^2]+1e-12).
    No source identity, channel index, oracle pair, or label enters the score.
    """
    functions, _ = official()
    post = record["post_covariance"].double().clone()
    pre = record["pre_covariance"].double().clone()
    post.diagonal().clamp_min_(0)
    if float(pre.diag().min()) < -1e-10 * max(1.0, float(pre.diag().abs().max())):
        raise FloatingPointError("Negative preactivation variance exceeds rounding tolerance")
    pre.diagonal().clamp_min_(0)
    score = functions["compute_correlation"](post.float()).clone()
    post_bad = post.diag() < POST_VARIANCE_FLOOR
    changed = post_bad[:, None] | post_bad[None, :]
    variance = pre.diag()
    deviation = variance.sqrt()
    pearson = pre / torch.outer(deviation, deviation).clamp_min(1e-30)
    mean = torch.as_tensor(record["mean"], dtype=torch.float64)
    energy = variance + mean.square()
    mse = (
        variance[:, None] + variance[None, :] - 2 * pre + (mean[:, None] - mean[None, :]).square()
    ).clamp_min(0)
    reconstruction = 1 - mse / (energy[:, None] + energy[None, :] + PRE_CONSTANT_VARIANCE)
    pre_bad = variance <= PRE_CONSTANT_VARIANCE
    fallback = torch.where(pre_bad[:, None] | pre_bad[None, :], reconstruction, pearson).clamp(
        -1, 1
    )
    score[changed] = fallback.float()[changed]
    if not torch.isfinite(score).all():
        raise FloatingPointError("Fallback similarities are nonfinite")
    return score, {
        "post_low_variance_features": int(post_bad.sum()),
        "pre_constant_features": int(pre_bad.sum()),
        "changed_off_diagonal_pairs": int(
            (changed & ~torch.eye(len(score), dtype=torch.bool)).sum()
        )
        // 2,
        "post_variance_floor": POST_VARIANCE_FLOOR,
        "pre_constant_variance": PRE_CONSTANT_VARIANCE,
    }


def official_specs(statistics, alpha, beta, policy="official"):
    functions, _ = official()
    result = []
    for record in statistics:
        covariance = record["post_covariance"].clone()
        diagonal = covariance.diag()
        if float(diagonal.min()) < -1e-10 * max(1.0, float(diagonal.abs().max())):
            raise FloatingPointError("Negative covariance variance exceeds rounding tolerance")
        covariance.diagonal().clamp_min_(0)
        if policy == "official":
            metric, details = {"covariance": covariance.float()}, {}
        elif policy == "constant-fallback":
            score, details = fallback_similarity(record)
            metric = {"cossim": score}  # Official API for a precomputed similarity.
        else:
            raise ValueError(policy)
        m, u = functions["match_tensors_zipit"](metric, r=0.5, a=alpha, b=beta)
        if not torch.isfinite(m).all() or not torch.isfinite(u).all():
            raise FloatingPointError("Official matching returned nonfinite coefficients")
        clusters = [torch.where(u[:, i] != 0)[0].tolist() for i in range(u.shape[1])]
        spec = map_spec(u.shape[0] // 2, clusters)
        spec["merge_matrix"] = m.tolist()  # Preserve upstream 1e-5 normalization.
        spec["matching"] = {
            "alpha": alpha,
            "beta": beta,
            "r": 0.5,
            "constant_post_features": int((diagonal <= 1e-12).sum()),
            "policy": policy,
            **details,
        }
        mapping = FieldMap(spec)
        torch.testing.assert_close(mapping.encoder, m, atol=0, rtol=0)
        torch.testing.assert_close(mapping.decoder, u, atol=0, rtol=0)
        result.append(spec)
    return result


@torch.inference_mode()
def reset_norms(model, images):
    """Official reset/CMA/train-pass procedure extended to tracked BN1d/2d/3d.

    Always FP32: the S2CNN custom FFT kernels require it. Images is an iterator
    of training batches only; no labels, gradients, or optimizer are used.
    """
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not norms:
        return {"normalizations": 0, "images": 0, "batches": 0}
    learned = {n: p.detach().clone() for n, p in model.named_parameters()}
    for layer in norms:
        assert layer.track_running_stats
        layer.reset_running_stats()
        layer.momentum = None
    model.train()
    count, batches = 0, 0
    for value in images:
        if len(value) < 2:
            raise ValueError("BN recalibration needs batches of at least two images")
        model(value)
        count += len(value)
        batches += 1
    model.eval()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, learned[name], atol=0, rtol=0)
    assert all(int(m.num_batches_tracked) == batches for m in norms)
    return {
        "normalizations": len(norms),
        "images": count,
        "batches": batches,
        "statistics": [
            {
                "features": m.num_features,
                "mean_min": float(m.running_mean.min()),
                "mean_max": float(m.running_mean.max()),
                "variance_min": float(m.running_var.min()),
                "variance_max": float(m.running_var.max()),
            }
            for m in norms
        ],
    }


def training_views(config, device, indices=None):
    source, ids, cached, _ = prepare(config)
    if indices is not None:
        assert len(np.unique(indices)) == len(indices) and np.isin(indices, ids).all()
        ids = np.asarray(indices)
    assert not np.intersect1d(ids, cached["base_ids"]).size
    rng = torch.Generator().manual_seed(20261029)
    # Fixed permutation and augmentation replayed identically for every variant.
    order = np.random.default_rng(20261029).permutation(ids)
    size = config["batch_size"]
    for start in range(0, len(order), size):
        images = source.data[order[start : start + size]].to(device)
        yield project(images, config["bandwidth"], rotations(len(images), rng)).float().div(
            255
        ).unsqueeze(1)


@torch.inference_mode()
def fallback_checks():
    def statistics(pre):
        pre = pre.double()
        post = pre.relu()
        pc, qc = pre - pre.mean(0), post - post.mean(0)
        return {
            "mean": pre.mean(0).tolist(),
            "pre_covariance": pc.T @ pc / len(pc),
            "post_covariance": qc.T @ qc / len(qc),
        }

    generator = torch.Generator().manual_seed(117)
    ordinary = statistics(torch.rand(128, 12, generator=generator) + 1)
    old = official_specs([ordinary], 0.3, 0.125)[0]
    new = official_specs([ordinary], 0.3, 0.125, "constant-fallback")[0]
    assert old["clusters"] == new["clusters"]
    torch.testing.assert_close(
        torch.tensor(old["merge_matrix"]), torch.tensor(new["merge_matrix"]), atol=0, rtol=0
    )
    t = torch.linspace(0, 1, 128)
    first = torch.stack(
        (
            1e-4 + 1e-4 * t,
            -3 - 0.1 * torch.sin(20 * t),
            torch.full_like(t, -2),
            torch.full_like(t, -7),
            t.square() + 1,
        ),
        1,
    )
    errors = []
    for permutation in (torch.arange(5), torch.tensor([2, 0, 4, 3, 1])):
        joint = torch.cat((first, first[:, permutation]), 1)
        record = statistics(joint)
        score, details = fallback_similarity(record)
        assert score[2, 3] < 0.99  # Different negative constants are not identical.
        for beta in (0.125, 1.0):
            spec = official_specs([record], 0.3, beta, "constant-fallback")[0]
            mapping = FieldMap(spec)
            restored = joint.relu() @ mapping.encoder.T @ mapping.decoder.T
            error = float((restored - joint.relu()).abs().max())
            assert error < 2e-5
            errors.append(error)
        # Score construction has no privileged source/channel index.
        order = torch.randperm(10, generator=generator)
        reordered = statistics(joint[:, order])
        other, _ = fallback_similarity(reordered)
        torch.testing.assert_close(other, score[order][:, order], atol=1e-6, rtol=1e-6)
    print(
        "PASS: unchanged ordinary matches, duplicate/permuted recovery with zero/near-zero post variance, distinct constants, and channel-order equivariance",
        flush=True,
    )
    return {
        "ordinary_matches_unchanged": True,
        "duplicate_and_permuted_reconstruction_max_error": max(errors),
        "distinct_constant_values_not_equated": True,
        "channel_order_equivariance": True,
    }


@torch.inference_mode()
def conformance_checks(device):
    functions, provenance = official()
    torch.manual_seed(18)
    results = []
    for beta in (0.125, 1.0):
        values = torch.randn(256, 12)
        values[:, -1] = 0  # Undefined correlation fixture follows official behavior.
        covariance = (values.T @ values / len(values)).double()
        specs = official_specs([{"post_covariance": covariance}], 0.3, beta)
        m, u = functions["match_tensors_zipit"](
            {"covariance": covariance.float()}, r=0.5, a=0.3, b=beta
        )
        torch.testing.assert_close(FieldMap(specs[0]).encoder, m, atol=0, rtol=0)
        # Compare native transport to official per-source transform/averaging.
        for kind in ("conv", "linear"):
            sources = (
                [Stage(nn.Conv2d(6, 6, 3).to(device), (6, 5, 5)) for _ in range(2)]
                if kind == "conv"
                else [Stage(nn.Linear(6, 6).to(device), (6,)) for _ in range(2)]
            )
            previous = FieldMap(specs[0]).to(device)
            following = FieldMap(specs[0]).to(device)
            compact, _ = compose(*sources, previous, following)
            transformed = []
            graph = SimpleNamespace(
                succs=lambda node: [], get_node_info=lambda node: {"chunk": None}
            )
            for origin, stage in enumerate(sources):
                layer = copy.deepcopy(stage.linear)
                context = SimpleNamespace(
                    merge=2 * following.encoder[:, origin * 6 : (origin + 1) * 6],
                    unmerge=previous.decoder[origin * 6 : (origin + 1) * 6],
                    graph=graph,
                )
                functions["handle_conv2d" if kind == "conv" else "handle_linear"](
                    context, True, 0, layer
                )
                functions["handle_conv2d" if kind == "conv" else "handle_linear"](
                    context, False, 0, layer
                )
                transformed.append(layer)
            torch.testing.assert_close(
                compact.linear.weight,
                (transformed[0].weight + transformed[1].weight) / 2,
                atol=1e-7,
                rtol=1e-6,
            )
            torch.testing.assert_close(
                compact.linear.bias,
                (transformed[0].bias + transformed[1].bias) / 2,
                atol=1e-7,
                rtol=1e-6,
            )
        normals = [nn.BatchNorm1d(6).to(device) for _ in range(2)]
        for layer in normals:
            layer.weight.uniform_(0.5, 1.5)
            layer.bias.normal_()
            layer.running_mean.normal_()
            layer.running_var.uniform_(0.3, 2)
        combined = merged_normalization(*normals, previous)
        transformed = []
        for origin, layer in enumerate(normals):
            layer = copy.deepcopy(layer)
            context = SimpleNamespace(
                merge=2 * previous.encoder[:, origin * 6 : (origin + 1) * 6], graph=graph
            )
            functions["handle_batchnorm2d"](context, True, 0, layer)
            transformed.append(layer)
        for name in ("weight", "bias", "running_mean", "running_var"):
            torch.testing.assert_close(
                getattr(combined, name),
                sum(getattr(n, name) for n in transformed) / 2,
                atol=1e-7,
                rtol=1e-6,
            )
        results.append({"beta": beta, "official_matching_and_conv_linear_bn_handlers": True})
    # Verify BN1d adaptation against the exact official BN2d reset body, in FP32.
    source = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU()).to(device)
    reference = nn.Sequential(nn.Conv2d(4, 4, 1), nn.BatchNorm2d(4), nn.ReLU()).to(device)
    reference[0].weight.copy_(source[0].weight[:, :, None, None])
    reference[0].bias.copy_(source[0].bias)
    reference[1].load_state_dict(source[1].state_dict())
    batches = [torch.randn(8, 4, device=device) * (i + 1) + i for i in range(4)]
    reset_norms(source, iter(batches))
    functions["reset_bn_stats"](reference, [(x[:, :, None, None], None) for x in batches])
    reference.eval()
    for name in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        torch.testing.assert_close(
            getattr(source[1], name), getattr(reference[1], name), atol=2e-6, rtol=2e-6
        )
    torch.testing.assert_close(
        source(batches[0]), reference(batches[0][:, :, None, None]).flatten(1), atol=2e-6, rtol=2e-6
    )
    print(
        "PASS: exact official matcher coefficients, official Conv/BN handlers, BN1d reset parity and immutable learned parameters",
        flush=True,
    )
    return {
        "official": provenance,
        "fixtures": results,
        "bn_reset_parity": True,
        "constant_fallback": fallback_checks(),
    }


def load_protocol(args):
    loaded = load_experiment(args.family, args.device, args.calibration_examples, fold_bn=False)
    protocol = loaded[-1]
    protocol.update(
        protocol=(
            "official-raw-zipit-v1"
            if args.matching_policy == "official"
            else "zipit-constant-fallback-v1"
        ),
        matching_policy=args.matching_policy,
        official_zipit=official()[1],
        matching="Pinned official match_tensors_zipit, unchanged: post-ReLU covariance, correlation denominator floor 1e-7, normalization epsilon 1e-5, r=.5; no custom fallback or affine correction.",
        normalization="Explicit BN1d; official parameter propagation (M for running variance, matching code rather than paper M squared); reset running statistics with momentum=None and replay all training images with augmentation.",
        statistics_adaptations="Float64 streaming moments and Haar-weighted sampled SO(3) coordinates, then float32 covariance into official matcher. Only tiny negative variances from rounding are clipped.",
        bn_adaptations="Official BN2d reset generalized to tracked BN1d/2d/3d; FP32 required by S2CNN FFT kernels, no autocast. No learned parameter updates.",
        bn_augmentation_seed=20261029,
        nonlinearity="Ordinary ReLU; no mean/scale affine-conjugated activation.",
    )
    if args.matching_policy == "constant-fallback":
        protocol["matching"] = (
            "Official greedy algorithm/coefficients; data-only preactivation Pearson fallback when a post variance is below 1e-7; normalized reconstruction similarity when a pre variance is <=1e-12. No oracle identities, labels, or affine activation changes."
        )
    return loaded


@torch.inference_mode()
def controls(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "conformance": conformance_checks(args.device),
        "adapter": adapter_checks(args.device),
        "exact_controls": [],
        "automatic_duplicate_diagnostics": [],
        "passed": False,
    }
    models, sources, config, images, loader, train, val, protocol = load_protocol(args)
    report["protocol"] = protocol
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=val)
    views, _ = next(iter(loader))
    probe = torch.cat((images[:4], views[:4, 1].to(args.device).float().div(255)))
    for native, staged in zip(models, sources):
        torch.testing.assert_close(staged(probe), native(probe), atol=3e-4, rtol=3e-4)
    original = sources[0](probe)
    transformed, permutation = permute(sources[0])
    torch.testing.assert_close(transformed(probe), original, atol=5e-4, rtol=3e-4)
    for case, second, plans in (
        ("duplicate", copy.deepcopy(sources[0]), None),
        ("permuted_copy", transformed, permutation),
    ):
        paired = [sources[0], second]
        specs = oracle_specs(sources[0], plans)
        for depth in sorted({1, min(3, len(specs)), len(specs)}):
            merged = MergedClassifier(paired, specs, depth, "raw").to(args.device).eval()
            torch.testing.assert_close(merged(probe), original, atol=1e-3, rtol=5e-4)
            rotated = probe.roll(config["bandwidth"] // 2, -1)
            torch.testing.assert_close(merged(rotated), sources[0](rotated), atol=1e-3, rtol=5e-4)
            record = {
                "case": case,
                "depth": depth,
                "max_prediction_error": float((merged(probe) - original).abs().max()),
            }
            report["exact_controls"].append(record)
        statistics = collect(paired, images, config["batch_size"])
        for beta in args.betas:
            specs = official_specs(statistics, args.alpha, beta, args.matching_policy)
            merged = MergedClassifier(paired, specs, len(specs), "raw").to(args.device).eval()
            prediction = merged(probe)
            # Greedy lossy matching has no exact-copy recovery theorem in the
            # presence of degenerate features. Report failures; do not substitute
            # a different matcher or call these exact transport failures.
            report["automatic_duplicate_diagnostics"].append(
                {
                    "case": case,
                    "beta": beta,
                    "recovered_source": torch.allclose(prediction, original, atol=1e-3, rtol=5e-4),
                    "max_prediction_error": float((prediction - original).abs().max()),
                    "constant_post_features": [
                        s["matching"]["constant_post_features"] for s in specs
                    ],
                    "matching_policy": args.matching_policy,
                    "layer_matching_details": [s["matching"] for s in specs],
                    "exact_correspondence_layers": sum(
                        {tuple(sorted(c)) for c in actual["clusters"]}
                        == {tuple(sorted(c)) for c in expected["clusters"]}
                        for actual, expected in zip(specs, oracle_specs(sources[0], plans))
                    ),
                    "hidden_layers": len(specs),
                }
            )
        write_json(args.output_dir / "summary.json", report)
    stats = collect(sources, images, config["batch_size"])
    specs = official_specs(stats, args.alpha, args.betas[0], args.matching_policy)
    merged = MergedClassifier(sources, specs, len(specs), "raw").to(args.device).eval()
    report["compact_vs_reference"] = reference_agreement(
        merged(probe), reference_forward(sources, specs, len(specs), "raw", probe)
    )
    report["reset_control"] = reset_norms(merged, iter(images[:64].split(config["batch_size"])))
    expected_bn = 3 if args.family == "s2cnn" else 0
    assert report["reset_control"]["normalizations"] == expected_bn
    path = args.output_dir / "reload_after_bn.pt"
    save_bundle(path, merged, args.family, config["bandwidth"])
    restored = load_bundle(path, args.device)
    torch.testing.assert_close(restored(probe), merged(probe), atol=1e-4, rtol=1e-5)
    # A full-width control must reproduce the independent mean-logit ensemble.
    full = [concatenation_spec(weight(s.linear).shape[0]) for s in sources[0][:-1]]
    merged = MergedClassifier(sources, full, len(full), "raw").to(args.device).eval()
    torch.testing.assert_close(
        merged(probe), sum(m(probe) for m in models) / 2, atol=1e-3, rtol=5e-4
    )
    recovered = all(x["recovered_source"] for x in report["automatic_duplicate_diagnostics"])
    if args.matching_policy == "constant-fallback" and not recovered:
        write_json(args.output_dir / "summary.json", report)
        raise RuntimeError(
            "Fallback policy failed automatic duplicate/permuted-copy recovery; independent sweep is blocked"
        )
    report["passed"] = True
    write_json(args.output_dir / "summary.json", report)
    write_json(
        args.output_dir / "complete.json",
        {
            "passed": True,
            "protocol": protocol,
            "automatic_duplicate_recovery": all(
                x["recovered_source"] for x in report["automatic_duplicate_diagnostics"]
            ),
            "scope": "Official-code conformance and exact transport gate; approximate automatic matching quality is reported separately.",
        },
    )
    print(json.dumps(report, indent=2), flush=True)


@torch.inference_mode()
def sweep(args):
    gate = json.loads((args.controls_dir / "complete.json").read_text())
    assert gate["passed"]
    assert gate["protocol"]["matching_policy"] == args.matching_policy
    if args.matching_policy == "constant-fallback":
        assert gate["automatic_duplicate_recovery"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, sources, config, images, loader, train, val, protocol = load_protocol(args)
    assert protocol["source_sha256"] == gate["protocol"]["source_sha256"]
    for name in ("merging.py", "zipit_protocol.py"):
        assert protocol["code_sha256"][name] == gate["protocol"]["code_sha256"][name]
    assert protocol["official_zipit"] == gate["protocol"]["official_zipit"]
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=val)
    source_data, full_training_ids, _, _ = prepare(config)
    del source_data
    np.save(args.output_dir / "bn_training_indices.npy", full_training_ids)
    protocol.update(
        bn_training_examples=len(full_training_ids),
        alpha=args.alpha,
        betas=args.betas,
        controls_dir=str(args.controls_dir),
        automatic_duplicate_recovery=gate["automatic_duplicate_recovery"],
    )
    report = {"protocol": protocol, "originals": [], "variants": {}}
    arrays = {}
    for seed, model in enumerate(models):
        metric, prediction = evaluate(model, loader, args.device)
        arrays[f"source{seed}__original"] = prediction
        baseline = copy.deepcopy(model)
        reset = reset_norms(baseline, training_views(config, args.device))
        calibrated, prediction = evaluate(baseline, loader, args.device)
        arrays[f"source{seed}__bn_reset"] = prediction
        report["originals"].append({"before": metric, "after": calibrated, "reset": reset})
    statistics = collect(sources, images, config["batch_size"])
    matching = {}
    hidden = len(statistics)
    depths = [1, 3, 5, 7, hidden] if args.family == "s2cnn" else [1, hidden]
    report["protocol"]["depths"] = sorted(set(depths))
    full = [concatenation_spec(weight(s.linear).shape[0]) for s in sources[0][:-1]]
    policies = (
        ["official", "constant-fallback"]
        if args.matching_policy == "constant-fallback"
        else ["official"]
    )
    report["protocol"]["compared_policies"] = policies
    cases = [
        ("ensemble", 0, None, "control", full),
        ("concatenation", hidden, None, "control", full),
    ]
    for beta in args.betas:
        for policy in policies:
            specs = official_specs(statistics, args.alpha, beta, policy)
            matching[f"{policy}__{beta}"] = specs
            cases += [
                (f"{policy}__beta{beta:g}__depth{d}", d, beta, policy, specs)
                for d in sorted(set(depths))
            ]
    write_json(args.output_dir / "matching.json", matching)
    lines = [
        f"# Raw ZipIt matching-policy comparison: {args.family}",
        "",
        "Pinned official greedy matcher; separately identified similarity policies; explicit BatchNorm; same weights/maps before and after a full augmented training pass resetting BN statistics. Identity internal orientation alignment. No affine correction, optimizer, or test data.",
        "",
        "Automatic duplicate diagnostics: "
        + str(gate["automatic_duplicate_recovery"])
        + ". Exact transport and official-code conformance passed.",
        "",
        "| Model | Policy | Depth | Beta | Original BN accuracy | Reset BN accuracy | Parameters |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for seed, metric in enumerate(report["originals"]):
        lines.append(
            f"| Original seed {seed} | source | 0 | - | {metric['before']['rotated_accuracy']:.4%} | {metric['after']['rotated_accuracy']:.4%} | {sum(p.numel() for p in models[seed].parameters())} |"
        )
    probe = images[:4]
    for name, depth, beta, policy, specs in cases:
        model = MergedClassifier(sources, specs, depth, "raw").to(args.device).eval()
        literal = reference_forward(sources, specs, depth, "raw", probe)
        numerical = reference_agreement(model(probe), literal)
        before, logits = evaluate(model, loader, args.device)
        arrays[f"{name}__before"] = logits
        if beta is None:
            expected = (arrays["source0__original"] + arrays["source1__original"]) / 2
            torch.testing.assert_close(
                torch.from_numpy(logits), torch.from_numpy(expected), atol=2e-3, rtol=8e-4
            )
        path = args.output_dir / "checkpoints" / f"{name}__before.pt"
        path.parent.mkdir(exist_ok=True)
        save_bundle(path, model, args.family, config["bandwidth"])
        reset = reset_norms(model, training_views(config, args.device))
        if args.family == "s2cnn":
            assert reset["images"] == len(full_training_ids)
        after, logits = evaluate(model, loader, args.device)
        arrays[f"{name}__after"] = logits
        if beta is None:
            expected = (arrays["source0__bn_reset"] + arrays["source1__bn_reset"]) / 2
            torch.testing.assert_close(
                torch.from_numpy(logits), torch.from_numpy(expected), atol=2e-3, rtol=8e-4
            )
        path = path.with_name(f"{name}__after.pt")
        save_bundle(path, model, args.family, config["bandwidth"])
        restored = load_bundle(path, args.device)
        torch.testing.assert_close(restored(probe), model(probe), atol=1e-4, rtol=1e-5)
        metric = {
            "before": before,
            "after": after,
            "matching_policy": policy,
            "depth": depth,
            "beta": beta,
            "parameters": sum(p.numel() for p in model.parameters()),
            "normalization_reset": reset,
            "compact_vs_reference_before_reset": numerical,
            "reload_passed": True,
            "checkpoint_after": str(path),
            "checkpoint_bytes": path.stat().st_size,
        }
        report["variants"][name] = metric
        lines.append(
            f"| {name} | {policy} | {depth} | {beta if beta is not None else '-'} | {before['rotated_accuracy']:.4%} | {after['rotated_accuracy']:.4%} | {metric['parameters']} |"
        )
        print(name, json.dumps(metric), flush=True)
        write_json(args.output_dir / "summary.json", report)
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        del model, restored
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    write_json(args.output_dir / "complete.json", {"variants": len(cases), "test_evaluated": False})


def traced_match(covariance, alpha, beta):
    """Observe the unchanged official function at its cluster-merge statement."""
    functions, _ = official()
    function = functions["match_tensors_zipit"]
    path = OFFICIAL / "matching_functions.py"
    line = next(
        i
        for i, value in enumerate(path.read_text().splitlines(), 1)
        if value.strip() == "permutation_matrix[:, row_idx] += permutation_matrix[:, col_idx]"
    )
    history = []

    def observe(frame, event, arg):
        if frame.f_code is not function.__code__:
            return None
        if event == "line" and frame.f_lineno == line:
            local = frame.f_locals
            pm, sims = local["permutation_matrix"], local["sims"]
            row, column = int(local["row_idx"]), int(local["col_idx"])
            left, right = [torch.where(pm[:, j] != 0)[0].tolist() for j in (row, column)]
            units = len(pm) // 2
            remaining = []
            for i in range(units):
                a, b = int(pm[i].argmax()), int(pm[units + i].argmax())
                if a != b and int(pm[:, a].sum()) == int(pm[:, b].sum()) == 1:
                    remaining.append({"field": i, "score": float(sims[a, b])})
            best = max(remaining, key=lambda x: x["score"]) if remaining else None
            history.append(
                {
                    "step": len(history) + 1,
                    "left": left,
                    "right": right,
                    "score": float(sims[row, column]),
                    "mixes_different_source_fields": len({i % units for i in left + right}) > 1,
                    "remaining_exact_singleton_pairs": len(remaining),
                    "best_remaining_exact_pair": best,
                    "budget_before": local["budget"].tolist(),
                }
            )
        return observe

    previous = sys.gettrace()
    sys.settrace(observe)
    try:
        m, u = function({"covariance": covariance.clone().float()}, r=0.5, a=alpha, b=beta)
    finally:
        sys.settrace(previous)
    return m, u, history


@torch.inference_mode()
def constant_feature_reproducer():
    """Minimal checkpoint-free reproduction of the observed greedy edge case."""
    t = torch.linspace(0, 1, 128)
    values = torch.stack((t + 1, 2 * t + 0.1 * torch.sin(20 * t) + 1, torch.zeros_like(t)), 1)
    joint = torch.cat((values, values), 1)
    centered = joint - joint.mean(0)
    covariance = centered.T @ centered / len(centered)
    function = official()[0]["match_tensors_zipit"]
    m, u = function({"covariance": covariance.clone()}, r=0.5, a=0.3, b=1.0)
    reconstructed = joint @ m.T @ u.T
    original_clusters = [torch.where(u[:, i] != 0)[0].tolist() for i in range(u.shape[1])]
    correlation = official()[0]["compute_correlation"](covariance)
    for i in range(3):
        correlation[i, i + 3] = correlation[i + 3, i] = 1.0
    rm, ru = function({"cossim": correlation}, r=0.5, a=0.3, b=1.0)
    corrected = joint @ rm.T @ ru.T
    error = float((reconstructed - joint).abs().max())
    repaired_error = float((corrected - joint).abs().max())
    assert any(len({i % 3 for i in c}) > 1 for c in original_clusters)
    assert error > 0.1 and repaired_error < 2e-5
    return {
        "source_features": "two correlated positive features and one identically zero feature; duplicated exactly",
        "official_clusters": original_clusters,
        "official_max_reconstruction_error": error,
        "known_copy_score_one_max_error": repaired_error,
        "interpretation": "The default zero-variance score makes a true identical pair lose to repeated merging of active features. Oracle counterfactual only, not a general correction.",
    }


def tensor_error(actual, expected):
    delta = (actual - expected).double()
    return {
        "max_absolute_error": float(delta.abs().max()),
        "relative_rms_error": float(
            delta.square().sum().div(expected.double().square().sum().clamp_min(1e-30)).sqrt()
        ),
    }


@torch.inference_mode()
def duplicate_trace(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    models, sources, config, images, loader, train, val, protocol = load_protocol(args)
    np.savez(args.output_dir / "indices.npz", calibration=train, validation=val)
    source = sources[0]
    paired = [source, copy.deepcopy(source)]
    statistics = collect(paired, images, config["batch_size"])
    views, _ = next(iter(loader))
    probe = torch.cat((images[:4], views[:4, 1].to(args.device).float().div(255)))
    natural = []
    value = probe
    for stage in source:
        before = stage.before(value)
        normalized = stage.normalization(before)
        pre = stage.linear(normalized)
        post = pre.relu() if stage.activation else pre
        natural.append({"normalized": normalized, "pre": pre, "post": post})
        value = post
    reference = value
    oracle = oracle_specs(source)
    epsilon_oracle = copy.deepcopy(oracle)
    for spec in epsilon_oracle:
        mapping = FieldMap(spec)
        spec["merge_matrix"] = (mapping.averaging * (2 / (2 + 1e-5))).tolist()
    report = {
        "protocol": protocol,
        "constant_feature_reproducer": constant_feature_reproducer(),
        "layers": [],
        "variants": {},
    }
    for index, record in enumerate(statistics):
        units = len(record["mean"]) // 2
        covariance = record["post_covariance"].clone()
        covariance.diagonal().clamp_min_(0)
        score = official()[0]["compute_correlation"](covariance.float())
        diagonal = covariance.diag()
        report["layers"].append(
            {
                "layer": index + 1,
                "source_fields": units,
                "post_variance_source": diagonal[:units].tolist(),
                "true_copy_correlations": [float(score[i, units + i]) for i in range(units)],
                "constant_fields_source": torch.where(diagonal[:units] <= 1e-12)[0].tolist(),
                "copy_correlations_below_point99": int(
                    (torch.diagonal(score[:units, units:]) < 0.99).sum()
                ),
            }
        )
    candidates = [("oracle_exact", oracle), ("oracle_upstream_epsilon", epsilon_oracle)]
    for beta in args.betas:
        specs = official_specs(statistics, args.alpha, beta)
        repaired = []
        for index, (record, spec) in enumerate(zip(statistics, specs)):
            covariance = record["post_covariance"].clone()
            covariance.diagonal().clamp_min_(0)
            m, u, history = traced_match(covariance, args.alpha, beta)
            torch.testing.assert_close(m, torch.tensor(spec["merge_matrix"]), atol=0, rtol=0)
            torch.testing.assert_close(u, FieldMap(spec).decoder, atol=0, rtol=0)
            units = spec["units"]
            layer = report["layers"][index]
            layer.setdefault("matches", {})[str(beta)] = {
                "clusters": spec["clusters"],
                "history": history,
                "first_nonidentity_merge": next(
                    (h for h in history if h["mixes_different_source_fields"]), None
                ),
                "exact_copy_clusters": sum(
                    sorted(c) == [c[0] % units, units + c[0] % units] for c in spec["clusters"]
                ),
                "mixed_identity_clusters": sum(
                    len({j % units for j in c}) > 1 for c in spec["clusters"]
                ),
            }
            # Oracle-only counterfactual: give each known identical pair score 1.
            # This diagnoses the similarity metric; it is not a general matcher.
            corr = official()[0]["compute_correlation"](covariance.float())
            for i in range(units):
                corr[i, units + i] = corr[units + i, i] = 1.0
            rm, ru = official()[0]["match_tensors_zipit"](
                {"cossim": corr}, r=0.5, a=args.alpha, b=beta
            )
            clusters = [torch.where(ru[:, j] != 0)[0].tolist() for j in range(ru.shape[1])]
            rspec = map_spec(units, clusters)
            rspec["merge_matrix"] = rm.tolist()
            repaired.append(rspec)
        candidates.extend(
            [(f"official_beta{beta:g}", specs), (f"known_copy_score_one_beta{beta:g}", repaired)]
        )
        # Keep all other interfaces exact to locate each map's independent effect.
        for index, spec in enumerate(specs):
            isolated = copy.deepcopy(oracle)
            isolated[index] = spec
            candidates.append((f"isolated_layer{index+1}_beta{beta:g}", isolated))
    lines = [
        f"# Duplicate-model trace: {args.family}",
        "",
        "Same checkpoint twice; same 256 training calibration images and eight training/validation probe views as the audited controls. No BN recalibration in the trace, so each change is attributable to matching or transport, rather than reset statistics.",
        "",
        "Known-copy score-one counterfactual uses oracle correspondence information and is a diagnostic only.",
        "",
        "| Variant | First post-ReLU relative RMS > 1e-4 | Maximum logit error | Relative logit RMS |",
        "|---|---:|---:|---:|",
    ]
    for name, specs in candidates:
        model = MergedClassifier(paired, specs, len(specs), "raw").to(args.device).eval()
        value, trace = probe, []
        previous = FieldMap(input_spec(source[0].input_shape[0])).to(args.device)
        for index, stage in enumerate(model.prefix):
            before = stage.before(value)
            normalized = stage.normalization(before)
            pre = stage.linear(normalized)
            value = stage.mapping.activate(pre)
            target = natural[index]
            pre_pair = stage.mapping.decode(pre).split(stage.mapping.units, 1)
            post_pair = stage.mapping.decode(value).split(stage.mapping.units, 1)
            entry = {
                "layer": index + 1,
                "pre": tensor_error(pre_pair[0], target["pre"]),
                "post": tensor_error(post_pair[0], target["post"]),
            }
            if stage.transform != "flatten":
                norm_pair = previous.decode(normalized).split(previous.units, 1)
                entry["normalized_input"] = tensor_error(norm_pair[0], target["normalized"])
            trace.append(entry)
            previous = stage.mapping
        logits = model.head(value)
        result = {
            "hidden_trace": trace,
            "logits": tensor_error(logits, reference),
            "first_post_relu_discrepancy": next(
                (r["layer"] for r in trace if r["post"]["relative_rms_error"] > 1e-4), None
            ),
            "compact_vs_literal": reference_agreement(
                logits, reference_forward(paired, specs, len(specs), "raw", probe)
            ),
        }
        report["variants"][name] = result
        print(
            name, json.dumps({k: v for k, v in result.items() if k != "hidden_trace"}), flush=True
        )
        lines.append(
            f"| {name} | {result['first_post_relu_discrepancy']} | {result['logits']['max_absolute_error']:.7g} | {result['logits']['relative_rms_error']:.7g} |"
        )
        write_json(args.output_dir / "summary.json", report)
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        del model
    write_json(
        args.output_dir / "complete.json", {"variants": len(candidates), "test_evaluated": False}
    )


TASK_PAIRS = {
    "cross23": (("digits0_4", 2), ("digits5_9", 3)),
    "cross32": (("digits0_4", 3), ("digits5_9", 2)),
    "sameA": (("digits0_4", 2), ("digits0_4", 3)),
    "sameB": (("digits5_9", 2), ("digits5_9", 3)),
}


def task_sources(args):
    """Load task checkpoints with shared views and explicit original-digit semantics."""
    from torch.utils.data import DataLoader, TensorDataset

    paths = [
        ROOT / f"results/spherical_mnist/classification/{task}/s2cnn/seed_{seed}/best.pt"
        for task, seed in TASK_PAIRS[args.pair]
    ]
    saved = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    config = saved[0]["config"]
    classes = [p["config"]["class_ids"] for p in saved]
    for p, (task, seed) in zip(saved, TASK_PAIRS[args.pair]):
        assert p["config"]["task"] == task and p["config"]["seed"] == seed
        assert p["config"]["num_classes"] == 5
        assert p["metadata"]["upstream_revision"] == saved[0]["metadata"]["upstream_revision"]
        for key in (
            "bandwidth",
            "split_seed",
            "validation_size",
            "evaluation_seed",
            "augmentation",
        ):
            assert p["config"][key] == config[key]
    source, training, cached, cache = prepare(config)
    native, sources, own_training = [], [], []
    for p, path, labels in zip(saved, paths, classes):
        own_train = training[np.isin(source.targets[training].numpy(), labels)]
        own_val = cached["base_ids"][np.isin(cached["labels"].numpy(), labels)]
        with np.load(path.parent / "split_indices.npz") as split:
            np.testing.assert_array_equal(split["train"], own_train)
            np.testing.assert_array_equal(split["validation"], own_val)
        own_training.append(own_train)
        model, _ = build("s2cnn", config["bandwidth"], num_classes=5)
        model.load_state_dict(p["state_dict"], strict=True)
        native.append(model.to(args.device).eval())
        sources.append(stack(model, "s2cnn", config["bandwidth"], fold_bn=False).to(args.device))
    union = sorted(set(classes[0] + classes[1]))
    training_ids = training[np.isin(source.targets[training].numpy(), union)]
    val_mask = torch.isin(cached["labels"], torch.tensor(union))
    val_ids = cached["base_ids"][val_mask.numpy()]
    assert not np.intersect1d(training_ids, val_ids).size
    n = args.calibration_examples
    if classes[0] == classes[1]:
        selected = own_training[0][:n]
    else:
        assert not set(classes[0]) & set(classes[1])
        selected = np.concatenate([own_training[0][: n // 2], own_training[1][: n - n // 2]])
    assert len(selected) == n and len(np.unique(selected)) == n
    selected = np.random.default_rng(20261028).permutation(selected)
    rng = torch.Generator().manual_seed(20261028)
    calibration = torch.cat(
        [
            project(source.data[ids].to(args.device), config["bandwidth"], rotations(len(ids), rng))
            .float()
            .div(255)
            .unsqueeze(1)
            for ids in np.array_split(selected, max(1, int(np.ceil(len(selected) / 32))))
        ]
    )
    loader = DataLoader(
        TensorDataset(cached["images"][val_mask, :, None], cached["labels"][val_mask]),
        batch_size=config["batch_size"],
        shuffle=False,
    )
    protocol = {
        "pair": args.pair,
        "source_tasks_and_seeds": TASK_PAIRS[args.pair],
        "source_checkpoints": [str(p) for p in paths],
        "source_sha256": [digest(p) for p in paths],
        "class_ids": classes,
        "official_zipit": official()[1],
        "code_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        "validation_cache": str(cache),
        "validation_examples": len(val_ids),
        "calibration_examples": len(selected),
        "bn_training_examples": len(training_ids),
        "calibration_sampling": "Equal source-task counts for disjoint tasks; one common subset for same-task controls. Digit labels select task membership only; no labels enter similarity scores or parameter fitting.",
        "matching_policy": "constant-fallback",
        "alpha": args.alpha,
        "betas": args.betas,
        "representation": "Whole SO(3) scalar group fields, identity internal orientation alignment",
        "heads": "Separate original five-class heads and their input BatchNorm, including at full hidden depth; concatenate logits, never average different task outputs",
        "batchnorm": "Replay the entire union of source training sets with fixed Haar rotations, seed 20261029; all active BN statistics reset; learned parameters unchanged",
        "evaluation": "Task-known five-class accuracy per head; official logit-evaluator joint accuracy with per-head softmax; raw concatenated-logit accuracy retained separately. No fitted calibration or parameter fitting.",
        "test_evaluated": False,
    }
    return (
        native,
        sources,
        config,
        classes,
        calibration,
        loader,
        selected,
        training_ids,
        val_ids,
        protocol,
    )


@torch.inference_mode()
def zipit_joint_accuracy(scores, labels, classes):
    """Official logit evaluation: softmax per task, then compare all classes.

    Preserve upstream's +2 and float32 arithmetic, including saturated-score
    ties; this is fixed normalization, with no fitted calibration parameters.
    """
    scores = torch.as_tensor(scores, dtype=torch.float32).cpu()
    labels = torch.as_tensor(labels).cpu()
    joint = torch.full((len(scores), 10), -torch.inf)
    offset = 0
    for ids in classes:
        joint[:, ids] = scores[:, offset : offset + len(ids)].softmax(-1) + 2
        offset += len(ids)
    assert offset == scores.shape[1]
    return float((joint.argmax(-1) == labels).double().mean())


@torch.inference_mode()
def task_evaluate(model, loader, classes, device):
    outputs, truth = [], []
    for views, labels in loader:
        value = views.to(device).float().div(255)
        outputs.append(model(value.flatten(0, 1)).reshape(len(views), 2, -1).cpu())
        truth.append(labels)
    logits, labels = torch.cat(outputs), torch.cat(truth)
    assert logits.shape[-1] == sum(map(len, classes))
    result, offset = {"per_task": []}, 0
    for ids in classes:
        lookup = torch.full((10,), -1, dtype=torch.long)
        lookup[ids] = torch.arange(len(ids))
        target = lookup[labels]
        mask = target >= 0
        assert mask.any()
        values = logits[mask, :, offset : offset + len(ids)]
        target = target[mask]
        probabilities = values.softmax(-1)
        result["per_task"].append(
            {
                "class_ids": ids,
                "examples": int(mask.sum()),
                "rotated_accuracy": float((values[:, 1].argmax(-1) == target).float().mean()),
                "unrotated_accuracy": float((values[:, 0].argmax(-1) == target).float().mean()),
                "rotated_cross_entropy": float(nn.functional.cross_entropy(values[:, 1], target)),
                "probability_invariance_error": float(
                    (probabilities[:, 0] - probabilities[:, 1]).square().sum(-1).mean()
                ),
            }
        )
        offset += len(ids)
    result["mean_task_accuracy"] = float(
        np.mean([m["rotated_accuracy"] for m in result["per_task"]])
    )
    if not set(classes[0]) & set(classes[1]):
        digits = torch.tensor(classes[0] + classes[1])
        result["joint_rotated_accuracy"] = float(
            (digits[logits[:, 1].argmax(-1)] == labels).float().mean()
        )
        result["raw_joint_rotated_accuracy"] = result["joint_rotated_accuracy"]
        result["zipit_joint_rotated_accuracy"] = zipit_joint_accuracy(logits[:, 1], labels, classes)
    return result, logits.numpy(), labels.numpy()


@torch.inference_mode()
def task_sweep(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    native, sources, config, classes, images, loader, train, bn_train, val, protocol = task_sources(
        args
    )
    np.savez(
        args.output_dir / "indices.npz", calibration=train, bn_training=bn_train, validation=val
    )
    full = [concatenation_spec(weight(s.linear).shape[0]) for s in sources[0][:-1]]
    hidden = len(full)
    assert all(0 <= d <= hidden for d in args.depths)
    probe = images[:8]
    control = {
        "passed": False,
        "conformance": conformance_checks(args.device),
        "adapter": adapter_checks(args.device),
        "source_checks": [],
        "duplicates": [],
    }
    for origin, (model, source) in enumerate(zip(native, sources)):
        torch.testing.assert_close(source(probe), model(probe), atol=3e-4, rtol=3e-4)
        transformed, permutations = permute(source)
        original = source(probe)
        torch.testing.assert_close(transformed(probe), original, atol=5e-4, rtol=3e-4)
        control["source_checks"].append({"source": origin, "native_staged_and_permutation": True})
        for case, other, plans in (
            ("duplicate", source, None),
            ("permuted", transformed, permutations),
        ):
            paired = [source, other]
            expected = torch.cat([original, original], 1)
            oracle = oracle_specs(source, plans)
            for depth in (0, 1, 3, hidden):
                exact = (
                    MergedClassifier(paired, oracle, depth, "raw", separate_heads=True)
                    .to(args.device)
                    .eval()
                )
                torch.testing.assert_close(exact(probe), expected, atol=1e-3, rtol=5e-4)
            statistics = collect(paired, images, config["batch_size"])
            for beta in args.betas:
                specs = official_specs(statistics, args.alpha, beta, "constant-fallback")
                exact = (
                    MergedClassifier(paired, specs, hidden, "raw", separate_heads=True)
                    .to(args.device)
                    .eval()
                )
                predicted = exact(probe)
                recovered = torch.allclose(predicted, expected, atol=1e-3, rtol=5e-4)
                control["duplicates"].append(
                    {
                        "source": origin,
                        "case": case,
                        "beta": beta,
                        "passed": recovered,
                        "max_prediction_error": float((predicted - expected).abs().max()),
                        "exact_correspondence_layers": sum(
                            {tuple(sorted(c)) for c in a["clusters"]}
                            == {tuple(sorted(c)) for c in b["clusters"]}
                            for a, b in zip(specs, oracle)
                        ),
                        "hidden_layers": hidden,
                    }
                )
                write_json(args.output_dir / "controls.json", control)
                if not recovered:
                    raise RuntimeError(
                        "Automatic recovery failed on a task checkpoint; stopping before independent merges"
                    )
    # Full-width multihead concatenation must reproduce both specialists separately.
    concat = (
        MergedClassifier(sources, full, hidden, "raw", separate_heads=True).to(args.device).eval()
    )
    torch.testing.assert_close(
        concat(probe), torch.cat([m(probe) for m in native], 1), atol=1e-3, rtol=5e-4
    )
    concat.class_ids = classes
    save_bundle(args.output_dir / "concatenation_control.pt", concat, "s2cnn", config["bandwidth"])
    restored = load_bundle(args.output_dir / "concatenation_control.pt", args.device)
    assert restored.class_ids == classes and restored.separate_heads
    torch.testing.assert_close(restored(probe), concat(probe), atol=1e-4, rtol=1e-5)
    control["passed"] = True
    write_json(args.output_dir / "controls.json", control)
    del concat, restored, exact
    statistics = collect(sources, images, config["batch_size"])
    matching = {
        str(beta): official_specs(statistics, args.alpha, beta, "constant-fallback")
        for beta in args.betas
    }
    write_json(args.output_dir / "matching.json", matching)
    total_parameters = sum(p.numel() for source in native for p in source.parameters())
    protocol.update(
        depths=args.depths, independent_parameters=total_parameters, controls_passed=True
    )
    report = {"protocol": protocol, "variants": {}}
    arrays = {}
    lines = [
        f"# Separate-head spherical merging: {args.pair}",
        "",
        "Task accuracies use the appropriate original five-class head. Joint accuracy follows the official logit evaluator: softmax within each task, then choose among all ten classes. Raw joint accuracy is retained separately in JSON. Full depth retains both heads. BN reset uses the training-set union. No optimizer or test data.",
        "",
        "| Model | Depth | Beta | A before | B before | A after BN | B after BN | Joint after BN | Parameters | Saved vs two sources |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cases = [("unmerged", 0, None, full)] + [
        (f"beta{beta:g}__depth{depth}", depth, beta, matching[str(beta)])
        for beta in args.betas
        for depth in args.depths
        if depth > 0
    ]
    for name, depth, beta, specs in cases:
        model = (
            MergedClassifier(sources, specs, depth, "raw", separate_heads=True)
            .to(args.device)
            .eval()
        )
        model.class_ids = classes
        numerical = reference_agreement(
            model(probe),
            reference_forward(sources, specs, depth, "raw", probe, separate_heads=True),
        )
        before, logits, truth = task_evaluate(model, loader, classes, args.device)
        arrays[f"{name}__before"] = logits
        arrays["original_digit_labels"] = truth
        if depth == 0:
            # Task-known unmerged metrics must reproduce each stored specialist.
            for origin, (task, seed) in enumerate(TASK_PAIRS[args.pair]):
                path = (
                    ROOT
                    / f"results/spherical_mnist/classification/{task}/s2cnn/seed_{seed}/complete.json"
                )
                expected = json.loads(path.read_text())["best_validation_accuracy"]
                assert abs(before["per_task"][origin]["rotated_accuracy"] - expected) < 1e-6
        directory = args.output_dir / "checkpoints"
        directory.mkdir(exist_ok=True)
        save_bundle(directory / f"{name}__before.pt", model, "s2cnn", config["bandwidth"])
        reset = reset_norms(model, training_views(config, args.device, bn_train))
        assert reset["images"] == len(bn_train)
        after, logits, _ = task_evaluate(model, loader, classes, args.device)
        arrays[f"{name}__after"] = logits
        path = directory / f"{name}__after.pt"
        save_bundle(path, model, "s2cnn", config["bandwidth"])
        restored = load_bundle(path, args.device)
        torch.testing.assert_close(restored(probe), model(probe), atol=1e-4, rtol=1e-5)
        parameters = sum(p.numel() for p in model.parameters())
        record = {
            "depth": depth,
            "beta": beta,
            "before": before,
            "after": after,
            "parameters": parameters,
            "saved_fraction": 1 - parameters / total_parameters,
            "normalization_reset": reset,
            "compact_vs_reference": numerical,
            "reload_passed": True,
            "checkpoint_after": str(path),
        }
        report["variants"][name] = record
        a, b = before["per_task"], after["per_task"]
        joint = (
            f"{after['zipit_joint_rotated_accuracy']:.4%}"
            if "zipit_joint_rotated_accuracy" in after
            else "n/a"
        )
        lines.append(
            f"| {name} | {depth} | {beta if beta is not None else '-'} | {a[0]['rotated_accuracy']:.4%} | {a[1]['rotated_accuracy']:.4%} | {b[0]['rotated_accuracy']:.4%} | {b[1]['rotated_accuracy']:.4%} | {joint} | {parameters} | {record['saved_fraction']:.2%} |"
        )
        write_json(args.output_dir / "summary.json", report)
        (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
        print(name, json.dumps(record), flush=True)
        del model, restored
    write_json(
        args.output_dir / "complete.json",
        {"variants": len(cases), "controls_passed": True, "test_evaluated": False},
    )


@torch.inference_mode()
def task_fit(args):
    """Frozen whole-field matches with the same anchored fit as the planar study."""
    args.output_dir.mkdir(parents=True, exist_ok=False)
    native, sources, config, classes, images, loader, train, bn_train, val, protocol = task_sources(
        args
    )
    reference = args.parent_run / args.pair
    old = json.loads((reference / "summary.json").read_text())
    if not json.loads((reference / "controls.json").read_text())["passed"]:
        raise ValueError("Original spherical source/matcher controls did not pass")
    if old["protocol"]["source_sha256"] != protocol["source_sha256"]:
        raise ValueError("Frozen spherical source checkpoints changed")
    with np.load(reference / "indices.npz") as ids:
        for key, value in (("calibration", train), ("bn_training", bn_train), ("validation", val)):
            np.testing.assert_array_equal(ids[key], value)
    reference_specs = json.loads((reference / "matching.json").read_text())["1.0"]
    statistics = collect(sources, images, config["batch_size"], max_depth=2)
    variants = {
        "official_fields": reference_specs,
        "equal_mean": fitted_field_specs(reference_specs, statistics, 0.0),
        "fit_half": fitted_field_specs(reference_specs, statistics, 0.5),
        "fit_full": fitted_field_specs(reference_specs, statistics, 1.0),
    }
    full = [concatenation_spec(weight(s.linear).shape[0]) for s in sources[0][:-1]]
    probe = images[:4]
    for model, staged in zip(native, sources):
        torch.testing.assert_close(model(probe), staged(probe), atol=3e-4, rtol=3e-4)
    checks = fitted_field_checks(args.device)
    write_json(args.output_dir / "controls.json", checks)
    torch.save(statistics, args.output_dir / "training_moments.pt")
    write_json(args.output_dir / "maps.json", variants)
    np.savez(
        args.output_dir / "indices.npz", calibration=train, bn_training=bn_train, validation=val
    )
    protocol.update(
        reference=str(reference),
        reference_matching_sha256=digest(reference / "matching.json"),
        depths=[1, 2],
        primary_depth=2,
        relative_ridge=1e-4,
        strengths=[0.0, 0.5, 1.0],
        fit="shared common.reconstruction.fit_decoder; raw post-ReLU moments; frozen beta=1 field clusters",
        fit_code_sha256=digest(ROOT / "common/reconstruction.py"),
        representation="channel mixing tensor identity on SO(3); complete orientation grids retained",
        evaluation="Task-aware and official-softmax joint validation accuracy before/after unchanged full-training BN reset; no test data or parameter training",
    )
    report, arrays = dict(protocol=protocol, variants={}), {}
    cases = [("unmerged", 0, full)] + [
        (f"{name}__depth{depth}", depth, specs)
        for name, specs in variants.items()
        for depth in (1, 2)
    ]
    directory = args.output_dir / "checkpoints"
    directory.mkdir()
    for name, depth, specs in cases:
        model = (
            MergedClassifier(sources, specs, depth, "raw", separate_heads=True)
            .to(args.device)
            .eval()
        )
        model.class_ids = classes
        numerical = reference_agreement(
            model(probe),
            reference_forward(sources, specs, depth, "raw", probe, separate_heads=True),
        )
        before, logits, truth = task_evaluate(model, loader, classes, args.device)
        arrays[f"{name}__before"] = logits
        arrays["original_digit_labels"] = truth
        reset = reset_norms(model, training_views(config, args.device, bn_train))
        assert reset["images"] == len(bn_train)
        after, logits, _ = task_evaluate(model, loader, classes, args.device)
        arrays[f"{name}__after"] = logits
        checkpoint = directory / f"{name}.pt"
        save_bundle(checkpoint, model, "s2cnn", config["bandwidth"])
        restored = load_bundle(checkpoint, args.device)
        torch.testing.assert_close(restored(probe), model(probe), atol=1e-4, rtol=1e-5)
        if name.startswith("official_fields") or name == "unmerged":
            key = "unmerged" if depth == 0 else f"beta1__depth{depth}"
            saved = old["variants"][key]
            if abs(saved["after"]["mean_task_accuracy"] - after["mean_task_accuracy"]) > 2e-4:
                raise AssertionError("Failed to reproduce saved spherical baseline")
        record = dict(
            depth=depth,
            before=before,
            after=after,
            normalization_reset=reset,
            compact_vs_reference=numerical,
            reload_passed=True,
            parameters=sum(p.numel() for p in model.parameters()),
            state_bytes=sum(t.numel() * t.element_size() for t in model.state_dict().values()),
            retained_source_prefixes=False,
            checkpoint=str(checkpoint),
        )
        report["variants"][name] = record
        write_json(args.output_dir / "summary.json", report)
        np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
        print(name, json.dumps(record), flush=True)
        del model, restored
    write_json(
        args.output_dir / "complete.json",
        dict(variants=len(cases), controls_passed=True, test_evaluated=False),
    )


def task_fit_report(args):
    """Read the two frozen cross-task fit runs without launching model inference."""
    import statistics

    output = args.output_dir or args.parent_run / "summary"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair in ("cross23", "cross32"):
        directory = args.parent_run / pair
        if not json.loads((directory / "complete.json").read_text())["controls_passed"]:
            raise ValueError("Incomplete spherical fitted-map run")
        summary = json.loads((directory / "summary.json").read_text())
        for name, row in summary["variants"].items():
            rows.append(dict(pair=pair, method=name, **row))
    means = []
    lines = [
        "# Whole-field spherical reconstruction fits",
        "",
        "Two cross-task seed pairs; complete SO(3) fields; frozen beta=1 matches, relative ridge 1e-4, strengths 0/.5/1. Validation only, no source training. Metrics below follow full-training BN reset.",
        "",
        "| Method | Task A | Task B | Task mean +/- SD | Joint |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in sorted({r["method"] for r in rows}):
        values = [r for r in rows if r["method"] == method]
        if len(values) != 2 or not all(r["reload_passed"] for r in values):
            raise ValueError("Unequal spherical fit coverage or failed reload")
        scores = [r["after"]["mean_task_accuracy"] for r in values]
        entry = dict(
            method=method,
            mean_task_accuracy=statistics.mean(scores),
            sd=statistics.stdev(scores),
            task_a_accuracy=statistics.mean(
                r["after"]["per_task"][0]["rotated_accuracy"] for r in values
            ),
            task_b_accuracy=statistics.mean(
                r["after"]["per_task"][1]["rotated_accuracy"] for r in values
            ),
            joint_accuracy=statistics.mean(
                r["after"]["zipit_joint_rotated_accuracy"] for r in values
            ),
        )
        means.append(entry)
        lines.append(
            f"| {method} | {100*entry['task_a_accuracy']:.2f}% | {100*entry['task_b_accuracy']:.2f}% | {100*entry['mean_task_accuracy']:.2f} +/- {100*entry['sd']:.2f}% | {100*entry['joint_accuracy']:.2f}% |"
        )
    write_json(output / "results.json", rows)
    write_json(output / "summary.json", dict(summary=means, seed_pairs=2, test_evaluated=False))
    (output / "report.md").write_text("\n".join(lines) + "\n")
    write_json(output / "complete.json", dict(rows=len(rows), pairs=2, test_evaluated=False))


def task_report(args):
    """Recompute ZipIt metrics from saved logits; no inference or fitting."""
    import csv

    parent = args.parent_run
    output = args.output_dir or parent / "zipit_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], {}
    functions, upstream = official()
    from torch.utils.data import DataLoader, TensorDataset

    class SavedScores(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, images):
            return images[:, :, 0, 0]

    scorer = SavedScores().eval()
    for pair in ("cross23", "cross32"):
        directory = parent / pair
        assert json.loads((directory / "complete.json").read_text())["controls_passed"]
        summary = json.loads((directory / "summary.json").read_text())
        classes = summary["protocol"]["class_ids"]
        assert not set(classes[0]) & set(classes[1])
        digits = np.asarray(classes[0] + classes[1])
        provenance[pair] = {
            "source_tasks_and_seeds": summary["protocol"]["source_tasks_and_seeds"],
            "class_ids": classes,
            "summary_sha256": digest(directory / "summary.json"),
            "predictions_sha256": digest(directory / "predictions.npz"),
        }
        with np.load(directory / "predictions.npz") as arrays:
            truth = arrays["original_digit_labels"]
            for name, variant in summary["variants"].items():
                for state in ("before", "after"):
                    scores = arrays[f"{name}__{state}"][:, 1]
                    assert scores.shape == (len(truth), len(digits))
                    assert np.isfinite(scores).all() and np.isin(truth, digits).all()
                    raw_joint = float(np.mean(digits[scores.argmax(-1)] == truth))
                    joint = zipit_joint_accuracy(scores, truth, classes)
                    tasks, offset = [], 0
                    for ids in classes:
                        mask = np.isin(truth, ids)
                        selected = scores[mask, offset : offset + len(ids)]
                        predicted = np.asarray(ids)[selected.argmax(-1)]
                        tasks.append(float(np.mean(predicted == truth[mask])))
                        offset += len(ids)
                    average = float(np.mean(tasks))
                    recorded = variant[state]
                    np.testing.assert_allclose(
                        [raw_joint, average, *tasks],
                        [
                            recorded["joint_rotated_accuracy"],
                            recorded["mean_task_accuracy"],
                            *[t["rotated_accuracy"] for t in recorded["per_task"]],
                        ],
                        atol=1e-7,
                        rtol=0,
                    )
                    # Execute the unchanged upstream evaluator on these same
                    # logits via a parameter-free prediction wrapper.
                    ordered = torch.empty_like(torch.from_numpy(scores.copy()))
                    ordered[:, torch.tensor(digits)] = torch.from_numpy(scores.copy())
                    evaluation = DataLoader(
                        TensorDataset(ordered[:, :, None, None], torch.from_numpy(truth)),
                        batch_size=512,
                        shuffle=False,
                    )
                    official_joint, official_average, official_tasks = functions[
                        "evaluate_logits_alltasks"
                    ](scorer, evaluation, classes, 10)
                    np.testing.assert_allclose(
                        [joint, average, *tasks],
                        [official_joint, official_average, *official_tasks],
                        atol=1e-12,
                        rtol=0,
                    )
                    rows.append(
                        {
                            "Pair": pair,
                            "Model": name,
                            "Depth": variant["depth"],
                            "Beta": variant["beta"],
                            "BN": state,
                            "Joint": 100 * joint,
                            "Raw Joint": 100 * raw_joint,
                            "Per Task Avg": 100 * average,
                            "Task A": 100 * tasks[0],
                            "Task B": 100 * tasks[1],
                            "Parameters": variant["parameters"],
                            "Saved (%)": 100 * variant["saved_fraction"],
                        }
                    )
    # Average corresponding configurations, with both beta settings retained.
    for name in dict.fromkeys(row["Model"] for row in rows):
        for state in ("before", "after"):
            group = [row for row in rows if row["Model"] == name and row["BN"] == state]
            assert len(group) == 2
            assert group[0]["Parameters"] == group[1]["Parameters"]
            result = {**group[0], "Pair": "mean_of_two_pairs"}
            for metric in ("Joint", "Raw Joint", "Per Task Avg", "Task A", "Task B"):
                result[metric] = float(np.mean([row[metric] for row in group]))
            rows.append(result)
    columns = list(rows[0])
    with (output / "evaluation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Spherical MNIST evaluation using ZipIt metric definitions",
        "",
        "Rotated validation views only. Joint: the official logit evaluator's per-task softmax normalization followed by a ten-class argmax, without task identity. Raw Joint: argmax over the original concatenated logits, retained separately. Per Task Avg: the unweighted mean of Task A (digits 0--4) and Task B (digits 5--9), choosing only within the known task's head. All values are percentages.",
        "",
        "Tables below use recalibrated BN for the unmerged reference and all merges. CSV/JSON also retain original-BN results. The reference runs both original specialists with separate heads; it is not a single source model or a learned router. Independent five-class heads differ from the CLIP-style training setup of the paper. Metrics exactly reproduce its official logit evaluator; training protocols are not an exact benchmark reproduction.",
        "",
        "Every row was recomputed from stored predictions and verified against the unchanged official evaluate_logits_alltasks function. Historical raw-joint and per-task metrics were also checked against the original summaries. No additional inference, fitted calibration, hyperparameter selection, or test-set evaluation was performed. Means use both seed pairings, not the better pairing.",
    ]
    for pair in ("mean_of_two_pairs", "cross23", "cross32"):
        lines += [
            "",
            f"## {pair}",
            "",
            "| Model | Depth | Beta | Joint | Raw Joint | Per Task Avg | Task A | Task B | Parameters | Saved |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            if row["Pair"] == pair and row["BN"] == "after":
                lines.append(
                    f"| {row['Model']} | {row['Depth']} | {row['Beta'] if row['Beta'] is not None else '-'} | {row['Joint']:.2f} | {row['Raw Joint']:.2f} | {row['Per Task Avg']:.2f} | {row['Task A']:.2f} | {row['Task B']:.2f} | {row['Parameters']} | {row['Saved (%)']:.2f}% |"
                )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        output / "summary.json",
        {
            "rows": rows,
            "provenance": provenance,
            "metrics_recomputed_and_verified": True,
            "official_evaluator_verified": upstream,
            "test_evaluated": False,
        },
    )
    print(f"Verified {len(rows)} rows; report: {output / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "setup",
            "check",
            "controls",
            "sweep",
            "trace",
            "task-sweep",
            "task-report",
            "fit-check",
            "task-fit",
            "task-fit-report",
        ),
    )
    parser.add_argument(
        "--parent-run",
        type=Path,
        default=ROOT / "results/spherical_mnist/merging/task_sweeps/job_28651430",
    )
    parser.add_argument("--pair", choices=TASK_PAIRS, default="cross23")
    parser.add_argument("--depths", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 7, 9])
    parser.add_argument("--family", choices=("s2cnn", "cnn"), default="s2cnn")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--controls-dir", type=Path)
    parser.add_argument("--calibration-examples", type=int)
    parser.add_argument(
        "--matching-policy", choices=("official", "constant-fallback"), default="official"
    )
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--betas", nargs="+", type=float, default=[0.125, 1.0])
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(71)
    if args.command == "setup":
        if not OFFICIAL.exists():
            subprocess.run(
                ["git", "clone", "https://github.com/gstoica27/ZipIt.git", str(OFFICIAL)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(OFFICIAL), "checkout", "--detach", ZIPIT_REVISION], check=True
            )
        print(json.dumps(official()[1], indent=2))
    elif args.command == "task-report":
        task_report(args)
    elif args.command == "task-fit-report":
        task_fit_report(args)
    elif args.command == "fit-check":
        result = fitted_field_checks(args.device)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            write_json(args.output_dir / "checks.json", result)
        print(json.dumps(result), flush=True)
    elif args.command == "check":
        print(json.dumps(conformance_checks(args.device), indent=2))
    else:
        if args.output_dir is None or (args.command == "sweep" and args.controls_dir is None):
            parser.error("Specify --output-dir and, for sweep, --controls-dir")
        args.calibration_examples = args.calibration_examples or (
            256 if args.command in ("controls", "trace") else 1024
        )
        {
            "controls": controls,
            "sweep": sweep,
            "trace": duplicate_trace,
            "task-sweep": task_sweep,
            "task-fit": task_fit,
        }[args.command](args)


if __name__ == "__main__":
    main()
