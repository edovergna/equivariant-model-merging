"""ModelNet mesh indexing and deterministic surface-density preprocessing."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import PurePosixPath
import hashlib
import os
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset

URL = 'https://modelnet.cs.princeton.edu/ModelNet40.zip'
OFFICIAL_COUNTS = {'train': 9843, 'test': 2468}
MODELNET_DATASETS = {
    'ModelNet40': (40, OFFICIAL_COUNTS, URL),
}


def index_archive(path, dataset='ModelNet40'):
    class_count, expected_counts, _ = MODELNET_DATASETS[dataset]
    splits = {key: {} for key in expected_counts}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if len(parts) != 4 or parts[0] != dataset or not parts[-1].endswith('.off'):
                continue
            _, category, split, filename = parts
            if split not in splits:
                raise ValueError(f'Unexpected official split: {entry.filename}')
            key = (category, filename)
            if key in splits[split]:
                raise ValueError(f'Duplicate mesh identity: {entry.filename}')
            splits[split][key] = entry.filename
    for split, expected in expected_counts.items():
        if len(splits[split]) != expected or len({category for category, _ in splits[split]}) != class_count:
            raise ValueError(f'Unexpected official {split} membership: {len(splits[split])} meshes')
    if splits['train'].keys() & splits['test'].keys():
        raise ValueError('Mesh identities overlap between the official splits')
    return splits


def plan_splits(official_train, seed, validation_fraction, dataset='ModelNet40'):
    """Fixed stratified validation holdout and equal-sized disjoint label sets."""
    if not 0 < validation_fraction < 1:
        raise ValueError('Validation fraction must be strictly between zero and one')
    classes = sorted({category for category, _ in official_train})
    class_count, _, _ = MODELNET_DATASETS[dataset]
    if len(classes) != class_count:
        raise ValueError(f'Expected {class_count} categories for {dataset}')
    rng = np.random.default_rng(seed)
    train, validation, counts = [], [], []
    for label, category in enumerate(classes):
        members = sorted(path for (name, _), path in official_train.items() if name == category)
        if len(members) < 2:
            raise ValueError(f'Category has insufficient examples: {category}')
        holdout = min(max(round(len(members) * validation_fraction), 1), len(members) - 1)
        index = rng.permutation(len(members))
        train.extend((members[i], label) for i in index[holdout:])
        validation.extend((members[i], label) for i in index[:holdout])
        counts.append(len(members) - holdout)

    # Draw a fixed set of partitions and retain the one with the smallest size imbalance.
    candidates = [sorted(rng.permutation(class_count)[:class_count // 2].tolist()) for _ in range(2048)]
    left = min(candidates, key=lambda ids: (abs(sum(counts) - 2*sum(counts[i] for i in ids)), ids))
    right = [i for i in range(class_count) if i not in left]
    return classes, dict(train=train, validation=validation), [left, right]


def read_off(contents):
    lines = [text for raw in contents.decode('utf-8-sig').splitlines()
             if (text := raw.partition('#')[0].strip())]
    if not lines or not lines[0].startswith('OFF'):
        raise ValueError('Expected an OFF header')
    header = lines[0][3:].strip()
    start = 1 if header else 2
    nvertices, nfaces, _ = map(int, (header or lines[1]).split())
    if nvertices < 3 or nfaces < 1 or len(lines) < start+nvertices+nfaces:
        raise ValueError('OFF mesh is empty or truncated')
    vertices = np.array([line.split()[:3] for line in lines[start:start+nvertices]], dtype=np.float64)
    if vertices.shape != (nvertices,3) or not np.isfinite(vertices).all():
        raise ValueError('Invalid OFF vertices')
    triangles = []
    for line in lines[start+nvertices:start+nvertices+nfaces]:
        values = line.split()
        count = int(values[0])
        face = list(map(int, values[1:count+1]))
        if len(face) != count or count < 3 or min(face) < 0 or max(face) >= nvertices:
            raise ValueError('Invalid OFF face')
        triangles.extend((face[0], left, right) for left,right in zip(face[1:-1],face[2:]))
    return vertices, np.array(triangles)


def surface_density(vertices, faces, size, samples, seed):
    if size < 4 or samples < 1:
        raise ValueError('Voxel size must be at least four and samples must be positive')
    lower, upper = vertices.min(0), vertices.max(0)
    extent = (upper-lower).max()
    if not extent > 0:
        raise ValueError('Degenerate mesh extent')
    vertices = (vertices-(upper+lower)/2)/extent
    a,b,c = vertices[faces].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    if not np.isfinite(area).all() or area.sum() == 0:
        raise ValueError('Mesh has no finite, positive-area faces')
    rng = np.random.default_rng(seed)
    # Stratify over total triangle area and use uniform barycentric coordinates.
    weights = np.cumsum(area)
    triangles = np.searchsorted(weights, (np.arange(samples)+rng.random(samples))*weights[-1]/samples,
                                side='right').clip(max=len(faces)-1)
    u,v = rng.random((2,samples,1))
    u = np.sqrt(u)
    points = (1-u)*a[triangles] + u*(1-v)*b[triangles] + u*v*c[triangles]
    lattice = points*(size-3) + (size-1)/2
    origin = np.floor(lattice).astype(np.int64)
    fraction = lattice-origin
    result = np.zeros(size**3)
    for offset in product((0,1), repeat=3):
        voxel = origin+offset
        address = (voxel[:,0]*size+voxel[:,1])*size+voxel[:,2]
        mass = np.where(offset,fraction,1-fraction).prod(1)
        result += np.bincount(address,weights=mass,minlength=len(result))
    # Bound input amplitude across meshes while keeping relative surface density.
    return (result.reshape(size,size,size) / result.max()).astype(np.float32)


_zip = None


def open_worker(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def voxel_job(job):
    member, size, samples = job
    seed = int.from_bytes(hashlib.sha256(member.encode()).digest()[:8],'little')
    try:
        return surface_density(*read_off(_zip.read(member)), size, samples, seed)
    except ValueError as error:
        raise ValueError(f'{member}: {error}') from error


def cache_voxels(archive, members, path, size, samples, workers):
    if path.exists():
        data = np.load(path,mmap_mode='r')
        if data.shape != (len(members),size,size,size) or data.dtype != np.float32:
            raise ValueError(f'Unexpected cached grid shape or dtype: {path}')
        return
    temporary = path.with_suffix(f'.{os.getpid()}.npy')
    try:
        target = np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,
                                           shape=(len(members),size,size,size))
        jobs = ((name,size,samples) for name,_ in members)
        with ProcessPoolExecutor(max_workers=workers,initializer=open_worker,initargs=(archive,)) as pool:
            for index, value in enumerate(pool.map(voxel_job,jobs,chunksize=8),1):
                target[index-1] = value
                if index % 1000 == 0:
                    print(f'{path.stem}: voxelized {index}/{len(members)}',flush=True)
        target.flush()
        del target
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Voxels(Dataset):
    def __init__(self, path, members, classes):
        self.path = path
        self.voxels = None
        self.indices = [(i, label) for i,(_,label) in enumerate(members) if label in classes]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self.voxels is None:
            self.voxels = np.load(self.path,mmap_mode='r')
        row,label = self.indices[index]
        return torch.from_numpy(self.voxels[row].copy())[None], label
