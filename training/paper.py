"""Train one or more specialist pairs with the paper's seed and width conventions."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from types import SimpleNamespace

from evaluation.paper import paper_width, source_path
from training.workflow import ARCHIVES, GROUPS, configuration, run


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dataset', choices=GROUPS)
    parser.add_argument('group')
    parser.add_argument('pair_count', type=int)
    parser.add_argument('first_pair', nargs='?', default=0, type=int)
    parser.add_argument('first_stage_fields', nargs='?', type=int)
    args = parser.parse_args()
    stop = args.first_pair + args.pair_count
    if args.group not in GROUPS[args.dataset]:
        parser.error(f'Expected one of {GROUPS[args.dataset]}')
    if not (0 <= args.first_pair < stop <= 5):
        parser.error('Pair IDs must be in 0 through 4')
    width = args.first_stage_fields if args.first_stage_fields is not None else paper_width(args.dataset, args.group)
    if width < 1:
        parser.error('First-stage width must be positive')
    if 'SLURM_ARRAY_TASK_ID' in os.environ:
        index = int(os.environ['SLURM_ARRAY_TASK_ID'])
        if not 0 <= index < args.pair_count:
            parser.error('Slurm array index must be smaller than PAIR_COUNT')
        pairs = (args.first_pair + index,)
    else:
        pairs = range(args.first_pair, stop)
    for pair in pairs:
        output = source_path(args.root, args.dataset, args.group, pair, width)
        options = SimpleNamespace(command='prepare', dataset=args.dataset, group=args.group, pair=pair,
                                  output=output, config=None, archive=None, device='cuda',
                                  fields=[width, 2 * width, 4 * width], task='both',
                                  reuse_voxels=None, prepare_workers=6)
        if args.dataset == 'modelnet40':
            from training.modelnet40.run import prepare

            reference = args.root / 'voxel_reference' / 'modelnet40'
            with lock(reference / '.prepare.lock'):
                if not (reference / 'ready.json').exists():
                    settings = configuration(options)
                    prepare(SimpleNamespace(out=reference, archive=ARCHIVES[args.dataset],
                                            prepare_workers=options.prepare_workers), settings)
            options.reuse_voxels = reference
        with lock(output / '.prepare.lock'):
            run(options)
        options.command = 'train'
        with lock(output / f'.train-{pair}.lock'):
            run(options)


if __name__ == '__main__':
    main()
