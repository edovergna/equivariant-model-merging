#!/usr/bin/env python3
"""Fetch a pinned upstream checkout and apply our reviewable QM9 training patch."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'fd4b2c86e3d00d8f80dfbb67f8c600dbcf793f22'
URL = 'https://github.com/niazoys/PlatonicTransformers.git'
PATCH = ROOT / 'patches/platonic-transformers/qm9-training.patch'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, default=ROOT / '.deps/PlatonicTransformers')
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    checkout.parent.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        subprocess.run(['git', 'clone', URL, str(checkout)], check=True)
        subprocess.run(['git', '-C', str(checkout), 'checkout', '--detach', REVISION], check=True)
    git = ['git', '-C', str(checkout)]
    actual = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    if actual != REVISION:
        raise SystemExit(f'Expected upstream {REVISION}, found {actual}; use a fresh checkout')
    diff = subprocess.check_output(git + ['diff', '--binary'], text=True)
    staged = subprocess.check_output(git + ['diff', '--cached'], text=True)
    if staged:
        raise SystemExit('Checkout has staged edits; refusing to replace them')
    if diff == PATCH.read_text():
        print(f'Already patched: {checkout}')
        return
    if diff:
        raise SystemExit('Checkout has local edits; refusing to replace them')
    subprocess.run(git + ['apply', '--check', str(PATCH)], check=True)
    subprocess.run(git + ['apply', str(PATCH)], check=True)
    print(f'Patched: {checkout}')


if __name__ == '__main__':
    main()
