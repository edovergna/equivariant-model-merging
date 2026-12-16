"""Install in the active environment, retaining an existing torch build.

Uses unmodified, pinned upstream source for lie-learn. Its PyPI sdist can omit
compiled extensions, and its newer wheel omits numerical tables; an editable
source installation preserves both. py3nj is optional for C4 and deliberately
not installed: escnn's SO(3) fallback is unused by this planar experiment.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LIE_REVISION = "edf012f5f60af320175d2e6269db78b984b5bfc3"


def pip(*arguments):
    subprocess.run([sys.executable, "-m", "pip", *arguments], check=True, cwd=ROOT)


def smoke_check():
    """Check the installed planar models without the retired legacy CLI."""
    code = """
import json
import torch
from training.planar.residual import build_residual_model
torch.set_num_threads(2)
for group in ('C4', 'D4'):
    model, metadata = build_residual_model(
        dict(fields=[1, 2, 4], blocks_per_stage=[1, 1, 1], input_channels=3, input_size=33),
        group=group,
    )
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 33, 33))
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()
    print(json.dumps(dict(**metadata, output_shape=list(logits.shape), device='cpu')))
"""
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)


def main():
    pip("install", "-r", str(ROOT / "requirements.txt"))
    dependencies = ROOT / ".deps"
    dependencies.mkdir(exist_ok=True)
    source = dependencies / f"lie_learn-{LIE_REVISION}"
    if not source.exists():
        url = f"https://github.com/AMLab-Amsterdam/lie_learn/archive/{LIE_REVISION}.tar.gz"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "lie_learn.tar.gz"
            urllib.request.urlretrieve(url, archive)
            checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
            with tarfile.open(archive) as handle:
                handle.extractall(dependencies, filter="data")
            (dependencies / "lie_learn_source.json").write_text(json.dumps(
                {"url": url, "revision": LIE_REVISION, "archive_sha256": checksum}, indent=2) + "\n")
    if not (source / "lie_learn/representations/SO3/pinchon_hoggan/J_dense_0-150.npy").exists():
        raise RuntimeError(f"Incomplete upstream source checkout at {source}")
    pip("install", "--no-deps", "-e", str(source))
    pip("install", "--no-deps", "escnn==1.0.11")
    sys.path.insert(0, str(ROOT))
    from merging.zipit_reference import REVISION, official

    zipit = dependencies / "ZipIt"
    if not zipit.exists():
        subprocess.run(["git", "clone", "https://github.com/gstoica27/ZipIt.git", str(zipit)], check=True)
        subprocess.run(["git", "-C", str(zipit), "checkout", "--detach", REVISION], check=True)
    official()
    smoke_check()
    print("Ready. escnn may warn about optional py3nj; C4 does not use SO(3) coefficients.")


if __name__ == "__main__":
    main()
