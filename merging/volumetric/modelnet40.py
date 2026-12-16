"""Run the standing cube-group baselines on the frozen ModelNet40 pair."""
import argparse
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import Subset

from merging.baselines import STANDING_PROTOCOL, STRUCTURED, complete_rows, depth_exclusion, preflight
from common.runtime import save_checkpoint, seed_everything, select_device, write_json
from training.volumetric.cube import ROTATIONS, rotation_group
from common.checksums import digest
from merging.volumetric.merge import Merged, make_maps, moments
from training.volumetric.model import CubeResNet
from training.volumetric.runtime import loader, runtime
from merging.volumetric.baselines import MAP_IDS, METHODS, PARENTS, atomic_torch_save, averaging_maps, project
from evaluation.volumetric import Ensemble, evaluate, loaded_maps, portable_maps, resources
from merging.planar.zipit import recalibrate_batch_norm
from training.modelnet40.data import MODELNET_DATASETS, Voxels
from training.modelnet40.run import ROOT, read
from merging.methods import selected_methods


class EvaluationVoxels(Voxels):
    """Expose the frozen voxel row IDs used by the shared cube evaluator."""

    def __init__(self, path, members, classes):
        super().__init__(path, members, classes)
        self.ids, self.labels = np.array(self.indices, dtype=np.int64).T


def load_source(root, index, config, classes, protocol_hash, device, image):
    directory = root / f'source_{index}'
    checkpoint = directory / 'best.pt'
    sha = digest(checkpoint)
    complete = read(directory / 'complete.json')
    if sha != complete['checkpoint_sha256']:
        raise ValueError(f'Specialist {index} checkpoint hash differs')
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    expected = dict(source=index, config=config, class_ids=classes,
                    protocol_sha256=protocol_hash, epoch=complete['epoch'])
    if any(state[key] != value for key, value in expected.items()):
        raise ValueError(f'Specialist {index} checkpoint metadata differs')
    model = CubeResNet(**config['model'], classes=classes).to(device).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    exported = model.export().eval()
    with torch.inference_mode():
        torch.testing.assert_close(exported(image), model(image), rtol=1e-6, atol=1e-6)
    return exported, sha, sum(p.numel() for p in model.parameters())


def run(args):
    preflight(METHODS)
    methods = selected_methods(getattr(args, 'methods', None))
    device = select_device(args.device)
    source, output = args.source, args.output
    frozen_path = source / 'protocol.json'
    frozen, ready = read(frozen_path), read(source / 'ready.json')
    protocol_hash = digest(frozen_path)
    config, tasks = frozen['config'], frozen['task_ids']
    group, rotations = rotation_group(config['model'].get('group_name', 'O'))
    matrices = ROTATIONS[list(rotations)].tolist()
    if protocol_hash != ready['protocol_sha256'] or frozen['group_ordering'] != matrices:
        raise ValueError('Frozen ModelNet protocol or cube action differs')
    dataset = config.get('dataset', 'ModelNet40')
    class_count, _, _ = MODELNET_DATASETS[dataset]
    labels = sorted(sum(tasks, []))
    if [len(task) for task in tasks] != [class_count // 2] * 2 or labels != list(range(class_count)):
        raise ValueError(f'Expected two disjoint, equally sized {dataset} tasks')
    for split in ('train', 'validation'):
        if digest(source / f'{split}.npy') != ready['voxel_sha256'][split]:
            raise ValueError(f'Frozen {split} voxel cache changed')
    train = EvaluationVoxels(source / 'train.npy', frozen['members']['train'], labels)
    validation = EvaluationVoxels(source / 'validation.npy', frozen['members']['validation'], labels)
    image = validation[0][0][None].to(device)
    models, hashes, native_parameters = zip(*(
        load_source(source, i, config, task, protocol_hash, device, image)
        for i, task in enumerate(tasks)))
    total_blocks = len(models[0].blocks)
    depth = args.depth or total_blocks
    if depth not in np.cumsum(config['model']['blocks']):
        raise ValueError('Shared depth must end at a stage boundary')
    seed, batch_size, sample_count, spatial_samples, ridge = 6123, 12, 504, 128, 1e-4
    permutation = np.random.default_rng(seed).permutation(len(train))
    calibration, normalization = permutation[:sample_count], permutation[sample_count:2*sample_count]
    code_files = (
        'merging/volumetric/modelnet40.py', 'training/modelnet40/data.py',
        'merging/methods.py', 'common/checksums.py',
        'training/volumetric/cube.py', 'training/volumetric/model.py', 'merging/volumetric/merge.py',
        'merging/volumetric/baselines.py', 'evaluation/volumetric.py', 'training/volumetric/runtime.py',
        'merging/planar/regular_ward.py', 'merging/planar/zipit.py',
        'merging/baselines.py', 'merging/reconstruction.py', 'common/runtime.py',
        'merging/zipit_reference.py', 'jobs/main.sh',
    )
    code_hashes = {path: digest(ROOT / path) for path in code_files}
    protocol = dict(protocol=STANDING_PROTOCOL, dataset=dataset, split='validation',
                    test_evaluated=False, training_protocol_sha256=protocol_hash,
                    voxel_sha256=ready['voxel_sha256'], source_sha256=list(hashes),
                    native_source_parameters=list(native_parameters), task_ids=tasks,
                    shared_blocks=depth, width_ratio=1.0, methods=list(methods),
                    target_fields=config['model']['fields'],
                    target_scalar_channels=[width * group.order for width in config['model']['fields']],
                    group_matrices=matrices, seed=seed, batch_size=batch_size,
                    calibration_rows=calibration.tolist(), normalization_rows=normalization.tolist(),
                    spatial_samples=spatial_samples, ridge=ridge, symmetry_examples=args.symmetry_examples,
                    scoring='task-aware classification with separate 20-class heads',
                    normalization='identity training views with cumulative running moments',
                    code_sha256=code_hashes, runtime=dict(runtime(device), group_order=group.order))
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError('Existing output has a different evaluation protocol')
    for relative in code_files:
        snapshot = output / 'code' / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, snapshot)
    write_json(protocol_path, protocol)

    maps_path = output / 'maps.pt'
    diagnostics_path = output / 'map_diagnostics.json'
    moments_path = output / 'moments.pt'
    if not diagnostics_path.exists():
        records = moments(models, loader(Subset(train, calibration), batch_size),
                          device, spatial_samples, seed, depth, sample_depth=total_blocks)
        variants, provenance = make_maps(records, 1.0, ridge, group)
        if depth == total_blocks:
            if 'weight_avg' in methods:
                variants['weight_avg'] = averaging_maps(records, False, group)
            if 'equiv_align_avg' in methods:
                variants['equiv_align_avg'] = averaging_maps(records, True, group)
        atomic_torch_save(records, moments_path)
        atomic_torch_save(portable_maps(variants), maps_path)
        write_json(diagnostics_path, dict(official=provenance, maps_sha256=digest(maps_path),
                   moments_sha256=digest(moments_path),
                   methods={key: {site: m.metadata for site, m in maps.items()}
                            for key, maps in variants.items()}))
    diagnostics = read(diagnostics_path)
    maps_hash = digest(maps_path)
    if maps_hash != diagnostics['maps_sha256'] or digest(moments_path) != diagnostics['moments_sha256']:
        raise ValueError('Saved moments or maps have changed')
    variants = loaded_maps(maps_path)
    norm = loader(Subset(train, normalization), batch_size)
    print('Standing merge maps ready', flush=True)

    def build(method):
        if method in PARENTS:
            parent = PARENTS[method]
            checkpoint = output / f'{parent}.pt'
            sha = digest(checkpoint)
            if read(output / f'{parent}.json')['checkpoint_sha256'] != sha:
                raise ValueError(f'Projection predecessor {parent} changed')
            model, _ = build(parent)
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'],
                                  strict=True)
            return project(model, group.name), dict(method=parent, checkpoint_sha256=sha)
        key = MAP_IDS[method]
        anchor = {'scalar_fit': 'scalar', 'regular_fit': 'regular'}.get(key, key)
        return Merged(models, variants[key], variants[anchor], depth, method in STRUCTURED), None

    rows = []
    for method in methods:
        path = output / f'{method}.json'
        prediction_path = output / f'{method}_predictions.pt'
        checkpoint = output / f'{method}.pt'
        if path.exists() and (row := read(path))['status'] == 'complete':
            if (digest(prediction_path) != row['prediction_sha256'] or
                    ('checkpoint_sha256' in row and digest(checkpoint) != row['checkpoint_sha256'])):
                raise ValueError(f'Completed {method} artifacts changed')
            rows.append(row)
            continue
        metadata = dict(method=method, split='validation', source_sha256=list(hashes), test_evaluated=False)
        if reason := depth_exclusion(method, depth, total_blocks):
            row = dict(**metadata, status='not_applicable', reason=reason)
            rows.append(row)
            write_json(path, row)
            continue
        started = time.perf_counter()
        try:
            data, classes = validation, tasks
            if method in ('source_a', 'source_b'):
                index = ('source_a', 'source_b').index(method)
                model, classes = models[index], [tasks[index]]
                data = EvaluationVoxels(validation.path, frozen['members']['validation'], tasks[index])
            elif method == 'ensemble':
                model = Ensemble(models)
            else:
                model, parent = build(method)
                model.requires_grad_(False)
                with torch.no_grad():
                    recalibrate_batch_norm(model, norm, device, sample_count, rotations=False)
                model.eval()
                save_checkpoint(checkpoint, model, dict(**metadata, maps_sha256=maps_hash, predecessor=parent))
                restored, _ = build(method)
                restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'],
                                         strict=True)
                with torch.inference_mode():
                    torch.testing.assert_close(restored.eval()(image), model(image), rtol=0, atol=0)
                del restored
                metadata.update(checkpoint_sha256=digest(checkpoint), predecessor=parent, strict_reload=True)
            setup_seconds = time.perf_counter() - started
            metrics, predictions = evaluate(model, data, batch_size, args.symmetry_examples,
                                            seed, device, classes, 'specialist', method in STRUCTURED, group.name)
            atomic_torch_save(predictions, prediction_path)
            row = dict(**metadata, **metrics, status='complete', resources=resources(model, image, device),
                       prediction_sha256=digest(prediction_path), setup_seconds=setup_seconds)
        except Exception as error:
            row = dict(**metadata, status='failed', reason=f'{type(error).__name__}: {error}')
        rows.append(row)
        write_json(path, row)
        print(method, row.get('accuracy', row.get('reason')), flush=True)
    passed = complete_rows(rows, methods)
    write_json(output / 'results.json', rows)
    write_json(output / 'complete.json', dict(passed=passed, split='validation', test_evaluated=False))
    if not passed:
        raise RuntimeError('Standing comparison has incomplete rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--depth', type=int)
    parser.add_argument('--symmetry-examples', type=int, default=160)
    args = parser.parse_args()
    if args.symmetry_examples < 40:
        parser.error('The rotation audit requires at least one example per class')
    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)
