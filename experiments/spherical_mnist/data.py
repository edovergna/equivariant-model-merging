"""Online spherical projection using the upstream interpolation stencil."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import MNIST
from models import ROOT, reference


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(None)
def grid(bandwidth, device, dtype):
    value = np.stack(reference("gendata").get_projection_grid(bandwidth))
    return torch.as_tensor(value, device=device, dtype=dtype)


def rotations(count, generator):
    # Reuse the paper repo's Haar-random rotation construction.
    random = torch.rand(count, 3, generator=generator).numpy()
    return np.stack([reference("gendata").rand_rotation_matrix(randnums=r) for r in random])


def project(images, bandwidth=30, matrices=None, dtype=torch.float32):
    """Match upstream's floor +/-1 interpolation and per-image uint8 scaling."""
    images = images.to(dtype=dtype)
    xyz = grid(bandwidth, str(images.device), dtype)
    xyz = xyz.unsqueeze(0).expand(len(images), -1, -1, -1)
    if matrices is not None:
        matrices = torch.as_tensor(matrices, device=images.device, dtype=dtype)
        xyz = torch.einsum("bij,bjhw->bihw", matrices, xyz)
    x, y, z0 = xyz.unbind(1)
    z = z0 + 1
    ray = -z / (z - 2.001)
    rx, ry = ((ray + 1) * x + 1.5) / 3 * 28, ((ray + 1) * y + 1.5) / 3 * 28
    ix, iy = rx.long(), ry.long()
    x0, x1, y0, y1 = ix - 1, ix + 1, iy - 1, iy + 1
    flat = images.flatten(1)

    def sample(a, b):
        valid = (a >= 0) & (a < 28) & (b >= 0) & (b < 28)
        index = (a.clamp(0, 27) * 28 + b.clamp(0, 27)).flatten(1)
        return flat.gather(1, index).reshape_as(a) * valid

    f0 = (x1 - rx) * sample(x0, y0) + (rx - x0) * sample(x1, y0)
    f1 = (x1 - rx) * sample(x0, y1) + (rx - x0) * sample(x1, y1)
    value = ((y1 - ry) * f0 + (ry - y0) * f1) * (z0 <= 1)
    lo, hi = value.amin((1, 2), keepdim=True), value.amax((1, 2), keepdim=True)
    return ((value - lo) / (hi - lo).clamp_min(1e-12) * 255).clamp(0, 255).to(torch.uint8)


def prepare(config):
    root = ROOT / "data/spherical_mnist"
    root.mkdir(parents=True, exist_ok=True)
    source = MNIST(str(ROOT / "data"), train=True, download=True)
    permutation = np.random.default_rng(config["split_seed"]).permutation(len(source))
    val_ids, train_ids = (
        permutation[: config["validation_size"]],
        permutation[config["validation_size"] :],
    )
    if config.get("train_limit") is not None:
        train_ids = train_ids[: config["train_limit"]]
    split_temp = root / f"split_indices_{os.getpid()}.npz"
    np.savez(split_temp, train=train_ids, validation=val_ids)
    split_temp.replace(root / "split_indices.npz")
    fingerprint = digest(__file__)[:12]
    path = (
        root
        / f"validation_b{config['bandwidth']}_{config['split_seed']}_{config['validation_size']}_{config['evaluation_seed']}_{fingerprint}.pt"
    )
    if not path.exists():
        rng = torch.Generator().manual_seed(config["evaluation_seed"])
        views = []
        for ids in np.array_split(val_ids, max(1, (len(val_ids) + 63) // 64)):
            images = source.data[ids]
            nonrotated = project(images, config["bandwidth"])
            rotated = project(images, config["bandwidth"], rotations(len(ids), rng))
            views.append(torch.stack((nonrotated, rotated), 1))
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(
            {
                "images": torch.cat(views),
                "labels": source.targets[val_ids],
                "base_ids": val_ids,
                "pipeline_sha256": digest(__file__),
                "evaluation_seed": config["evaluation_seed"],
            },
            temporary,
        )
        temporary.replace(path)
    cached = torch.load(path, map_location="cpu", weights_only=False)
    np.testing.assert_array_equal(cached["base_ids"], val_ids)
    return source, train_ids, cached, path
