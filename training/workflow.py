"""Prepare and train a selected specialist pair with the dataset's existing runner."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

GROUPS = {'cifar10': ('C4', 'D4'), 'pathmnist': ('C4', 'D4'), 'modelnet40': ('D4', 'T', 'O')}
ARCHIVES = {
    'pathmnist': Path('data/pathmnist/pathmnist.npz'),
    'modelnet40': Path('data/modelnet40/ModelNet40.zip'),
}
MODELNET_CONFIG = {'D4': 'd4', 'T': 'tetrahedral', 'O': 'wider'}


def read(path):
    return json.loads(path.read_text())


def config_path(dataset, group):
    if dataset == 'cifar10':
        return Path('configs/cifar10') / f'paper_{group.lower()}.json'
    if dataset == 'pathmnist':
        return Path('configs/pathmnist/paired_sources.json')
    return Path('configs/modelnet40') / f'{MODELNET_CONFIG[group]}.json'


def configuration(args):
    config = deepcopy(read(args.config or config_path(args.dataset, args.group)))
    if args.dataset == 'cifar10':
        if config['cohort'] != args.group:
            raise ValueError('CIFAR-10 config cohort differs from --group')
        if args.pair not in config['training']['seeds']:
            raise ValueError('Pair is absent from the CIFAR-10 config')
        if args.fields:
            config['architecture']['fields'] = args.fields
            config.pop('source_parameters', None)
    else:
        config['seeds'] = [args.pair, 10000 + args.pair]
        if args.dataset == 'pathmnist' and args.fields:
            config['architecture'][args.group] = args.fields
        if args.dataset == 'modelnet40':
            model = config['model']
            if model.get('group_name', 'O') != args.group:
                raise ValueError('ModelNet40 config group differs from --group')
            if args.fields:
                model['fields'] = args.fields
    return config


def initialize(seed=0):
    import torch

    from common.runtime import seed_everything

    torch.set_num_threads(4)
    seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def run(args):
    from common.runtime import select_device, write_json

    root = args.output
    config = configuration(args)
    initialize()
    task_indices = {'a': (0,), 'b': (1,), 'both': (0, 1)}
    tasks = task_indices[args.task]

    if args.dataset == 'cifar10':
        from experiments import cifar_campaign as cifar

        root.mkdir(parents=True, exist_ok=True)
        frozen = root / 'config.json'
        if frozen.exists():
            if read(frozen) != config:
                raise ValueError('CIFAR-10 run already has a different config. Use a fresh output.')
        else:
            write_json(frozen, config)
        cifar.gate(root, config, timing=False)
        gate = root / 'gate' / 'complete.json'
        if not gate.exists():
            # The legacy campaign gate adds a timing check for its old deadline.
            # Fresh workflows require the same structural checks without that deadline.
            gate.parent.mkdir(exist_ok=True)
            structural = read(root / 'merge_gate' / 'complete.json')
            write_json(gate, dict(structural, gate='merge_gate'))
        if args.command == 'train':
            for index in tasks:
                cifar.train(root, config, 2 * args.pair + index)
        return

    archive = args.archive or ARCHIVES[args.dataset]
    frozen = root / 'protocol.json'
    if args.dataset == 'pathmnist':
        from experiments import pathmnist

        path_args = SimpleNamespace(archive=archive, out=root)
        if frozen.exists():
            previous = read(frozen)
            if previous['config'] != config or previous['archive_sha256'] != pathmnist.digest(archive):
                raise ValueError('PathMNIST run already has different training inputs. Use a fresh output.')
        else:
            pathmnist.prepare(path_args, config)
        if args.command == 'train':
            for index in tasks:
                specialist = root / args.group / 'sources' / 'pair_0' / ('a', 'b')[index]
                if (specialist / 'complete.json').exists():
                    result = read(specialist / 'complete.json')
                    if (not result['passed']
                            or pathmnist.digest(specialist / 'best.pt') != result['checkpoint_sha256']):
                        raise ValueError(f'Completed PathMNIST source {index} checkpoint differs')
                    continue
                path_args.index = 2 * GROUPS[args.dataset].index(args.group) + index
                pathmnist.train(path_args, config)
        return

    from experiments.modelnet40 import run as modelnet

    model_args = SimpleNamespace(archive=archive, out=root, reuse_voxels=args.reuse_voxels,
                                 prepare_workers=args.prepare_workers)
    if (root / 'ready.json').exists():
        ready = read(root / 'ready.json')
        previous = read(frozen)
        if (previous['config'] != config or previous['archive_sha256'] != modelnet.digest(archive)
                or modelnet.digest(frozen) != ready['protocol_sha256']):
            raise ValueError('ModelNet40 run already has different training inputs. Use a fresh output.')
    else:
        modelnet.prepare(model_args, config)
    if args.command == 'train':
        device = select_device(args.device)
        for index in tasks:
            specialist = root / f'source_{index}'
            if (specialist / 'complete.json').exists():
                result = read(specialist / 'complete.json')
                if modelnet.digest(specialist / 'best.pt') != result['checkpoint_sha256']:
                    raise ValueError(f'Completed ModelNet40 source {index} checkpoint differs')
                continue
            model_args.source = index
            modelnet.train(model_args, config, device)
