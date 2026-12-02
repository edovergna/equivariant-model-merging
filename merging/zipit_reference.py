"""Load unchanged pinned ZipIt functions without optional graph-runner dependencies."""

import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess

import torch

REVISION = "1b6ca40ba7fa6203b3bb5511d404f756d3274372"
ROOT = Path(__file__).resolve().parents[1]


@lru_cache(None)
def official():
    directory = ROOT / ".deps/ZipIt"
    git = ["git", "-C", str(directory)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise RuntimeError("Official ZipIt checkout does not match the pinned revision")
    if subprocess.check_output(git + ["status", "--porcelain"], text=True):
        raise RuntimeError("Official ZipIt checkout has local changes")
    wanted = {
        "matching_functions.py": {
            "remove_col",
            "compute_correlation",
            "add_bias_to_mats",
            "match_tensors_zipit",
        },
        "model_merger.py": {"handle_conv2d", "handle_batchnorm2d"},
    }
    namespace = {"torch": torch}
    hashes = {}
    for filename, names in wanted.items():
        path = directory / filename
        functions = [
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        if {node.name for node in functions} != names:
            raise RuntimeError(f"Missing official functions: {filename}")
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return namespace, dict(
        repository="https://github.com/gstoica27/ZipIt",
        revision=REVISION,
        source_sha256=hashes,
        adaptation="unchanged matcher and handlers; architecture-specific graph adapter",
    )


@lru_cache(None)
def official_graph():
    """Load pinned graph/model/transport classes unchanged, without optional runners.

    Plotting, FLOP profiling and the external special-merge registry are not
    invoked. The actual graph construction, metrics, ModelMerge and recursive
    MergeHandler code are preserved; no propagation method is reimplemented.
    """
    from abc import ABC, abstractmethod
    from collections import defaultdict
    from copy import deepcopy
    from enum import Enum
    import pdb
    from time import time

    import networkx as nx
    from torch import nn
    from torch.nn import functional as F
    from tqdm.auto import tqdm

    functions, provenance = official()  # Also verifies pinned HEAD and clean checkout.
    namespace = dict(functions, ABC=ABC, abstractmethod=abstractmethod,
                     defaultdict=defaultdict, deepcopy=deepcopy, Enum=Enum, pdb=pdb,
                     time=time, nx=nx, nn=nn, F=F, init=nn.init, tqdm=tqdm,
                     __name__="zipit_graph_reference")
    wanted = {
        "graphs/base_graph.py": {"FeatureReshapeHandler", "NodeType", "BIGGraph"},
        "graphs/resnet_graph.py": {"ResNetGraph"},
        "models/resnets.py": {"_weights_init", "BasicBlock", "ResNet"},
        "metric_calculators.py": {"MetricCalculator", "CovarianceMetric", "MeanMetric"},
        "model_merger.py": {"MergeHandler", "MergedModelStop", "ModelMerge"},
    }
    hashes = dict(provenance["source_sha256"])
    for filename, names in wanted.items():
        path = ROOT / ".deps/ZipIt" / filename
        nodes = [n for n in ast.parse(path.read_text()).body
                 if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        if {n.name for n in nodes} != names:
            raise RuntimeError(f"Missing official graph definitions: {filename}")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    return namespace, dict(provenance, source_sha256=hashes,
                           adaptation="unchanged official ResNet graph, ModelMerge and recursive handlers; optional plotting/profiling paths unused")


def audit_resnet_transport(transport_conv, transport_norm):
    """Compare complete official graph propagation with our operator algebra.

    Use the author's postactivation ResNet-20 with all three stages, identity
    and projection skips. Equal, unequal/within-source and actual greedy maps
    are supplied identically to both constructions. This audits transport, not
    accuracy or equivalence of postactivation and preactivation architectures.
    """
    import copy

    namespace, provenance = official_graph()
    rows = []
    for fixture in ("corresponding", "unequal_within_source", "official_greedy"):
        torch.manual_seed(9081)
        sources = [namespace["ResNet"](namespace["BasicBlock"], [3, 3, 3], w=.25,
                                      num_classes=5).eval() for _ in range(2)]
        # Nontrivial BN values expose propagation/scaling errors hidden by defaults.
        with torch.no_grad():
            for origin, source in enumerate(sources):
                for module in source.modules():
                    if isinstance(module, torch.nn.BatchNorm2d):
                        module.weight.uniform_(.5, 1.5)
                        module.bias.uniform_(-.3, .3)
                        module.running_mean.uniform_(-.2, .2)
                        module.running_var.uniform_(.5, 1.5)
                        module.num_batches_tracked.fill_(10 + 2 * origin)
        graphs = [namespace["ResNetGraph"](copy.deepcopy(s)).graphify() for s in sources]
        engine = namespace["ModelMerge"](*graphs, device="cpu")
        images = torch.randn(4, 3, 16, 16)
        # Official hooks define the map sites; the greedy case uses their metrics.
        engine.compute_metrics(((images, torch.zeros(4, dtype=torch.long)),),
                               {"covariance": namespace["CovarianceMetric"]})
        by_key, by_node = {}, {}
        for node in sorted(engine.metrics):
            successors = [graphs[0].get_node_info(n)["layer"] for n in graphs[0].succs(node)]
            child = successors[0]
            width = engine.metrics[node]["covariance"].shape[0] // 2
            if child.endswith(".conv2"):
                key = child.rsplit(".", 1)[0]
            elif child == "avgpool":
                key = "stage3"
            elif child.startswith("layer2.0."):
                key = "stage1"
            elif child.startswith("layer3.0."):
                key = "stage2"
            else:
                raise AssertionError(f"Unexpected official map site: {successors}")
            if fixture == "official_greedy":
                m, u = namespace["match_tensors_zipit"](
                    engine.metrics[node], r=.5, a=.3, b=1.)
            else:
                u = torch.eye(width).repeat(2, 1)
                if fixture == "unequal_within_source":
                    u[1].zero_(); u[1, 0] = 1
                    u[width + 1].zero_(); u[width + 1, 1] = 1
                m = (u / u.sum(0)).T
            by_key[key] = (m, u)
            by_node[node] = (m, u)
        if len(by_node) != 12 or not all(f"stage{s}" in by_key for s in (1, 2, 3)):
            raise AssertionError("Expected nine branch and three stream map sites")
        # Use official N-source scaling, split, recursion, and final averaging.
        for node in engine.metrics:
            engine.metrics[node]["audit_node"] = node
        engine.compute_transformations(lambda metric, *_a, **_kw: by_node[metric["audit_node"]])
        engine.apply_transformations()
        target = copy.deepcopy(sources[0])
        engine.merged_model = target
        target.load_state_dict(engine.get_merged_state_dict(), strict=True)
        engine.clear_hooks()
        target.eval()

        actual = copy.deepcopy(sources[0])
        m, _ = by_key["stage1"]
        actual.conv1 = transport_conv([s.conv1 for s in sources], m, torch.eye(3).repeat(2, 1))
        actual.bn1 = transport_norm([s.bn1 for s in sources], m, None)
        for stage in (1, 2, 3):
            stream_m, stream_u = by_key[f"stage{stage}"]
            for index, block in enumerate(getattr(actual, f"layer{stage}")):
                original = [getattr(s, f"layer{stage}")[index] for s in sources]
                mh, uh = by_key[f"layer{stage}.{index}"]
                previous = by_key[f"stage{stage-1}"][1] if stage > 1 and index == 0 else stream_u
                block.conv1 = transport_conv([b.conv1 for b in original], mh, previous)
                block.bn1 = transport_norm([b.bn1 for b in original], mh, None)
                block.conv2 = transport_conv([b.conv2 for b in original], stream_m, uh)
                block.bn2 = transport_norm([b.bn2 for b in original], stream_m, None)
                if len(block.shortcut):
                    block.shortcut[0] = transport_conv([b.shortcut[0] for b in original], stream_m, previous)
                    block.shortcut[1] = transport_norm([b.shortcut[1] for b in original], stream_m, None)
        with torch.no_grad():
            u = by_key["stage3"][1]
            actual.linear.weight.copy_(sum(s.linear.weight @ ui for s, ui in zip(sources, u.chunk(2))) / 2)
            actual.linear.bias.copy_(sum(s.linear.bias for s in sources) / 2)
        actual.eval()
        max_state_error = 0.
        counter_differences = []
        for key, expected in target.state_dict().items():
            value = actual.state_dict()[key]
            if key.endswith("num_batches_tracked"):
                if not torch.equal(value, expected):
                    counter_differences.append(key)
                torch.testing.assert_close(value, expected, atol=0, rtol=0)
                continue
            torch.testing.assert_close(value, expected, atol=2e-6, rtol=2e-5)
            max_state_error = max(max_state_error, float((value-expected).abs().max()))
        with torch.inference_mode():
            expected, value = target(images), actual(images)
            torch.testing.assert_close(value, expected, atol=3e-5, rtol=3e-4)
        rows.append(dict(fixture=fixture, map_sites=len(by_node), state_max_error=max_state_error,
                         logits_max_error=float((value-expected).abs().max()),
                         counter_differences=counter_differences, passed=True))
    return dict(all_passed=True, fixtures=rows, official=provenance,
                scope="Complete unchanged official graph engine vs our transport on author's postactivation ResNet-20; no predictive-performance claim")
