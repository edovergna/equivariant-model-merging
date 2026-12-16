"""Train and merge specialist pairs for configured datasets and symmetry groups."""
import argparse
from pathlib import Path

from merging.methods import METHODS
from training.workflow import GROUPS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'train', 'merge'):
        command = commands.add_parser(name)
        command.add_argument('dataset', choices=GROUPS)
        command.add_argument('group', choices=('C4', 'D4', 'T'))
        command.add_argument('--pair', type=int, choices=range(5), default=0,
                             metavar='{0,1,2,3,4}')
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--archive', type=Path, help='Local PathMNIST or ModelNet archive')
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cuda',
                             help='ModelNet device. Planar workflows use CUDA.')
        if name == 'merge':
            command.add_argument('--source', type=Path, required=True)
            command.add_argument('--depth', type=int)
            command.add_argument('--method', choices=METHODS, action='append',
                                 help='Repeat for several methods. The default runs the full suite.')
        else:
            command.add_argument('--config', type=Path)
            command.add_argument('--fields', type=int, nargs=3, metavar=('STAGE1', 'STAGE2', 'STAGE3'))
            command.add_argument('--task', choices=('a', 'b', 'both'), default='both')
            command.add_argument('--reuse-voxels', type=Path)
            command.add_argument('--prepare-workers', type=int, default=6)
    commands.add_parser('methods', help='List selectable standing methods')
    args = parser.parse_args()
    if args.command == 'methods':
        return args
    if args.group not in GROUPS[args.dataset]:
        parser.error(f'{args.dataset} supports {", ".join(GROUPS[args.dataset])}')
    if args.dataset in ('cifar10', 'pathmnist') and args.device != 'cuda':
        parser.error('Planar workflows use CUDA')
    if args.command == 'merge' and args.depth is not None and args.depth < 1:
        parser.error('--depth must be positive')
    if getattr(args, 'fields', None) and min(args.fields) < 1:
        parser.error('--fields must be positive')
    return args


def main():
    args = parse_args()
    if args.command == 'methods':
        print('\n'.join(METHODS))
        return
    if args.command == 'merge':
        from merging.workflow import run
    else:
        from training.workflow import run
    run(args)


if __name__ == '__main__':
    main()
