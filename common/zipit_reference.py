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
