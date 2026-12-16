"""Local relative calibration reconstruction error for Appendix C.1."""
from statistics import mean

import torch

from merging.reconstruction import reconstruction_error


def relative_raw_error(record, mapping):
    moment = record['product'].double()
    merge, unmerge = mapping.merge.double(), mapping.unmerge.double()
    projected = merge @ moment
    error = moment.trace() - 2 * (projected * unmerge.T).sum()
    error += ((projected @ merge.T) * (unmerge.T @ unmerge)).sum()
    return float(error.clamp_min(0) / moment.trace())


def fit_error(root, dataset, group, pair, width, depth, method):
    from evaluation.paper import depth_paths, source_path

    _, validation = depth_paths(root, dataset, group, pair, width, depth)
    directory = validation
    if dataset == 'cifar10':
        directory = source_path(root, dataset, group, pair, width) / 'maps' / f'pair_{pair}'
    elif dataset == 'pathmnist':
        directory = validation.parent
    records = torch.load(directory / 'moments.pt', weights_only=True, map_location='cpu')
    if dataset == 'modelnet40':
        from evaluation.volumetric import loaded_maps

        name = 'regular_fit' if method == 'equizipit_fit' else 'regular'
        maps = loaded_maps(directory / 'maps.pt')[name]
        return mean(reconstruction_error(record['product'] / record['count'],
                                         maps[key].merge.double(), maps[key].unmerge.double())
                    for key, record in records.items())
    from merging.planar.zipit import ZipMap

    name = 'regular_full' if method == 'equizipit_fit' else 'regular_equal'
    maps = torch.load(directory / 'maps.pt', weights_only=dataset != 'cifar10',
                      map_location='cpu')['variants'][name]
    if dataset == 'pathmnist':
        maps = [ZipMap(**mapping) for mapping in maps]
    return mean(relative_raw_error(record, mapping) for record, mapping in zip(records, maps, strict=True))
