#!/usr/bin/env python3
"""Pin and patch the official S2CNN and isolated LieLearn checkouts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    (
        "sem_seg_s2cnn",
        "https://github.com/JanEGerken/sem_seg_s2cnn.git",
        "9a7093e28704cc3c317fa68d4f41ae3ef461c93d",
        "modern-runtime.patch",
    ),
    (
        "spherical-lie-learn",
        "https://github.com/AMLab-Amsterdam/lie_learn.git",
        "edf012f5f60af320175d2e6269db78b984b5bfc3",
        "lie-learn-compat.patch",
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records = []
    for name, url, revision, patch_name in SOURCES:
        checkout = ROOT / ".deps" / name
        patch = ROOT / "patches/sem-seg-s2cnn" / patch_name
        if not checkout.exists():
            if args.check:
                raise RuntimeError(f"Missing checkout: {checkout}")
            subprocess.run(["git", "clone", url, str(checkout)], check=True)
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", revision], check=True
            )
        git = ["git", "-C", str(checkout)]
        if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != revision:
            raise RuntimeError(f"Unexpected revision in {checkout}")
        if subprocess.check_output(git + ["diff", "--cached"], text=True):
            raise RuntimeError(f"Staged edits in {checkout}")
        diff = subprocess.check_output(git + ["diff", "--binary"], text=True)
        if diff != patch.read_text():
            if diff or args.check:
                raise RuntimeError(f"Unexpected/unapplied patch in {checkout}")
            subprocess.run(git + ["apply", "--check", str(patch)], check=True)
            subprocess.run(git + ["apply", str(patch)], check=True)
        records.append(
            {
                "repository": url,
                "revision": revision,
                "checkout": str(checkout),
                "patch": str(patch.relative_to(ROOT)),
                "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
            }
        )
    path = ROOT / ".deps/spherical_sources.json"
    path.write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
