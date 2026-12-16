"""Run selected validation merges on a frozen specialist pair."""
from types import SimpleNamespace

from merging.methods import selected_methods
from training.workflow import ARCHIVES, initialize, read


def run(args):
    from common.runtime import artifact_path

    initialize()
    methods = selected_methods(args.method)
    source, output = artifact_path(args.source), args.output
    if output.resolve() == source.resolve():
        raise ValueError('Use a separate merge output directory')

    if args.dataset == 'cifar10':
        from training import cifar10 as cifar_campaign
        from merging import cifar10 as cifar_standing

        config = read(source / 'config.json')
        if config['cohort'] != args.group:
            raise ValueError('CIFAR-10 source group differs from --group')
        depth = args.depth or sum(config['architecture']['blocks_per_stage'])
        if depth not in config['merging']['shared_blocks']:
            raise ValueError('Depth is absent from the source config')
        cifar_campaign.maps(source, config, args.pair)
        cifar_standing.run(source, output, args.pair, depth, methods)
        return

    config = read(source / 'protocol.json')['config']
    if config['seeds'] != [args.pair, 10000 + args.pair]:
        raise ValueError('Source seeds differ from --pair')
    if args.dataset == 'pathmnist':
        from merging import pathmnist as pathmnist_standing

        if args.depth is not None and args.depth not in (3, 9):
            raise ValueError('PathMNIST sharing depth must be 3 or 9')
        pathmnist_standing.run(SimpleNamespace(source=source, output=output, group=args.group,
                                               depth=args.depth, methods=methods,
                                               archive=args.archive or ARCHIVES['pathmnist']))
        return

    from merging.volumetric import modelnet40 as standing

    dataset = config.get('dataset', 'ModelNet40')
    if dataset.lower() != args.dataset or config['model'].get('group_name', 'O') != args.group:
        raise ValueError('ModelNet source dataset or group differs from the requested merge')
    standing.run(SimpleNamespace(source=source, output=output, depth=args.depth, methods=methods,
                                 device=args.device, symmetry_examples=160))
