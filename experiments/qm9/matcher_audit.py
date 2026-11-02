"""Decision-level comparison with pinned, unchanged official ZipIt matching."""

import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from matching import collect_graph, correlations, identity_element, zip_clusters
from runtime import ROOT, PAIRS, file_hash, load_sources, prepare_data


REVISION = "1b6ca40ba7fa6203b3bb5511d404f756d3274372"
TRIVIAL = SimpleNamespace(
    G=1,
    elements=torch.eye(3)[None],
    cayley_table=torch.zeros(1, 1, dtype=torch.long),
    inverse_indices=torch.zeros(1, dtype=torch.long),
)


def official():
    directory = ROOT / ".deps/ZipIt"
    git = ["git", "-C", str(directory)]
    assert subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == REVISION
    assert not subprocess.check_output(git + ["status", "--porcelain"], text=True)
    path = directory / "matching_functions.py"
    names = {"remove_col", "add_bias_to_mats", "compute_correlation", "match_tensors_zipit"}
    functions = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert {n.name for n in functions} == names
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["match_tensors_zipit"], path


def trace(function, marker, invoke, capture):
    """Observe original function bodies without altering their decisions."""
    source, start = inspect.getsourcelines(function)
    line = start + next(i for i, value in enumerate(source) if marker in value)
    history = []

    def observer(frame, event, arg):
        if frame.f_code is not function.__code__:
            return None
        if event == "line" and frame.f_lineno == line:
            history.append(capture(frame.f_locals))
        return observer

    previous = sys.gettrace()
    sys.settrace(observer)
    try:
        result = invoke()
    finally:
        sys.settrace(previous)
    return result, history


def pair(left, right):
    return sorted([sorted(left), sorted(right)])


def custom_capture(local):
    i, j = local["i"], local["j"]
    clusters = [sorted(c) for c in local["clusters"]]
    return {
        "pair": pair(clusters[i], clusters[j]),
        "score": float(local["best"][0]),
        "raw_score": float(local["raw"]),
        "clusters": clusters,
        "penalties": local["penalties"].copy(),
        "used": local["used"].copy(),
        "budget": local["budget"],
    }


def official_capture(local):
    pm, scores = local["permutation_matrix"], local["sims"]
    i, j = int(local["row_idx"]), int(local["col_idx"])
    clusters = [torch.where(pm[:, k] != 0)[0].tolist() for k in range(pm.shape[1])]
    return {
        "pair": pair(clusters[i], clusters[j]),
        "score": float(scores[i, j]),
        "clusters": clusters,
        "origins": local["original_model"].tolist(),
        "remaining_budget": local["budget"].tolist(),
        "_scores": scores.clone(),
    }


def candidate_scores(custom, upstream, candidate, score):
    """Score/admissibility of either selected pair in the common prefix state."""
    i, j = [custom["clusters"].index(c) for c in candidate]
    width = len(score) // 2
    origins = [{s // width for s in c} for c in candidate]
    same = len(origins[0]) == len(origins[1]) == 1 and origins[0] == origins[1]
    allowed = not same or custom["used"][next(iter(origins[0]))] < custom["budget"]
    raw = float(score[np.ix_(*candidate)].min())
    rank = raw * custom["penalties"][i] * custom["penalties"][j]
    oi, oj = [upstream["clusters"].index(c) for c in candidate]
    official_score = float(upstream["_scores"][oi, oj])
    return {
        "pair": candidate,
        "raw_complete_link": raw,
        "custom_score": rank if allowed else None,
        "custom_allowed": allowed,
        "official_score": official_score if np.isfinite(official_score) else None,
        "official_allowed": bool(np.isfinite(official_score)),
    }


def compare(score, alpha=0.3, beta=1.0):
    """Give both unchanged matchers precisely the same float32 similarities."""
    function, _ = official()
    score = np.asarray(score, dtype=np.float32)
    assert np.isfinite(score).all() and np.allclose(score, score.T, atol=1e-6)
    (clusters, _), custom = trace(
        zip_clusters,
        "if same:",
        lambda: zip_clusters(score[None], TRIVIAL, alpha=alpha, beta=beta),
        custom_capture,
    )
    (m, u), upstream = trace(
        function,
        "permutation_matrix[:, row_idx] +=",
        lambda: function({"cossim": torch.from_numpy(score.copy())}, r=0.5, a=alpha, b=beta),
        official_capture,
    )
    # Instrumentation must leave the exact upstream returned coefficients intact.
    plain_m, plain_u = function({"cossim": torch.from_numpy(score.copy())}, r=0.5, a=alpha, b=beta)
    assert torch.equal(m, plain_m) and torch.equal(u, plain_u)
    first = None
    for step, (left, right) in enumerate(zip(custom, upstream), 1):
        if left["pair"] != right["pair"]:
            assert sorted(left["clusters"]) == sorted(right["clusters"])
            choices = [
                candidate_scores(left, right, c, score) for c in (left["pair"], right["pair"])
            ]
            tied = all(c["official_allowed"] and c["custom_allowed"] for c in choices)
            tied = tied and abs(choices[0]["custom_score"] - choices[1]["custom_score"]) <= 1e-7
            tied = tied and abs(choices[0]["official_score"] - choices[1]["official_score"]) <= 1e-7
            first = {
                "step": step,
                "choices": choices,
                "near_tie_in_both": bool(tied),
                "custom_used_before": left["used"],
                "custom_budget_per_source": left["budget"],
                "official_remaining_budget_before": right["remaining_budget"],
            }
            break
    for item in upstream:
        del item["_scores"]
    canonical_custom = sorted([sorted(c) for c in clusters])
    canonical_official = sorted([torch.where(u[:, k] != 0)[0].tolist() for k in range(u.shape[1])])
    return {
        "alpha": alpha,
        "beta": beta,
        "steps": len(custom),
        "first_difference": first,
        "same_final_partition": canonical_custom == canonical_official,
        "custom_trace": custom,
        "official_trace": upstream,
        "custom_partition": canonical_custom,
        "official_partition": canonical_official,
        "coefficient_note": "Compare partitions; official M also divides by cluster size + 1e-5.",
    }


def checks():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(256, 12)).astype(np.float32)
    duplicate = np.corrcoef(np.concatenate([x, x], axis=1), rowvar=False).astype(np.float32)
    for beta in (0.125, 1.0):
        result = compare(duplicate, beta=beta)
        assert result["same_final_partition"] and result["first_difference"] is None
    # Singleton-group specialization must agree with the original masked group.
    group = SimpleNamespace(
        G=2,
        cayley_table=torch.tensor([[0, 1], [1, 0]]),
        inverse_indices=torch.tensor([0, 1]),
        elements=torch.stack([torch.eye(3), torch.diag(torch.tensor([-1.0, -1.0, 1.0]))]),
    )
    score = np.corrcoef(x[:, :8], rowvar=False).astype(np.float32)
    masked = np.stack([score, np.full_like(score, -np.inf)])
    a, _ = zip_clusters(masked, group)
    b, _ = zip_clusters(score[None], TRIVIAL)
    assert a == b
    # A valid correlation matrix: six highly correlated fields plus ten weakly
    # correlated ones. This forces repeated cluster merges, unlike duplicates.
    repeated = np.full((16, 16), 0.02, dtype=np.float32)
    high = [0, 1, 2, 8, 9, 10]
    repeated[np.ix_(high, high)] = 0.99
    np.fill_diagonal(repeated, 1.0)
    assert np.linalg.eigvalsh(repeated).min() > 0
    result = compare(repeated)
    assert result["first_difference"] is not None
    print(
        json.dumps(
            {"checks_passed": True, "repeated_cluster_first_difference": result["first_difference"]}
        )
    )


def run(args):
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    function, path = official()
    checks()
    models, _, checkpoints, splits = load_sources()
    train = splits["train"][: args.calibration_examples]
    assert len(train) > 0
    # prepare_data requires a probe; its validation batch is never evaluated.
    data = prepare_data(models["alpha"], splits["val"][:8], train)
    np.save(args.output_dir / "training_indices.npy", train)
    features = {}
    for task, model in models.items():
        features[task] = collect_graph([model], data.calibration, args.device, preactivations=True)[
            0
        ]
        print(f"Collected training activations: {task}", flush=True)
    report = {
        "protocol": {
            "official_revision": REVISION,
            "official_source_sha256": file_hash(path),
            "code_sha256": {
                n: file_hash(Path(__file__).parent / n) for n in ("matcher_audit.py", "matching.py")
            },
            "checkpoints": checkpoints,
            "checkpoint_sha256": {t: file_hash(p) for t, p in checkpoints.items()},
            "calibration_examples": len(train),
            "group_shifts_enabled": False,
            "identical_float32_score_matrix": True,
            "statistics": "existing QM9 correlations",
            "official_api": "cossim: bypass official covariance conversion to isolate matcher logic",
            "test_evaluated": False,
            "validation_evaluated": False,
            "parameter_fitting": False,
        },
        "cases": {},
    }
    lines = [
        "# Transformer matcher decision audit",
        "",
        "Same training activations and float32 score matrices; group shifts disabled.",
        "",
        "| Pair | Interface | Beta | First different step | Same final partition |",
        "|---|---|---:|---:|---|",
    ]
    matrices = {}
    for first, second in PAIRS:
        a, b = features[first], features[second]
        group = models[first].net.group
        names = list(args.nodes)
        residual_names = [n for n in a if n.startswith(("residual/", "middle/"))]
        needed = set(names) - {"residual_tied"}
        if "residual_tied" in names:
            needed.update(residual_names)
        tables = {
            n: correlations(a[n], b[n], group, args.device, combined=True)[identity_element(group)]
            for n in sorted(needed)
        }
        if "residual_tied" in names:
            tables["residual_tied"] = np.mean([tables[n] for n in residual_names], axis=0)
        for node in names:
            score = tables[node]
            matrices[f"{first}_{second}__{node}"] = score
            for beta in args.betas:
                key = f"{first}_{second}__{node}__beta{beta:g}"
                result = compare(score, beta=beta)
                report["cases"][key] = result
                difference = result["first_difference"]
                step = difference["step"] if difference else "none"
                lines.append(
                    f"| {first}/{second} | {node} | {beta:g} | {step} | {result['same_final_partition']} |"
                )
                print(key, "first_difference", difference, flush=True)
                (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
                (args.output_dir / "report.md").write_text("\n".join(lines) + "\n")
        np.savez_compressed(args.output_dir / "score_matrices.npz", **matrices)
    (args.output_dir / "complete.json").write_text(
        json.dumps({"cases": len(report["cases"])}) + "\n"
    )
