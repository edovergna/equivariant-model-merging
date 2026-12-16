"""Reproduce the six paper settings and aggregate the reported experiments."""
import argparse
from collections import defaultdict
import csv
from importlib import import_module
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

from evaluation.planar_test import read, write
from training.workflow import ARCHIVES, GROUPS, config_path

SETTINGS = [(dataset, group) for dataset, groups in GROUPS.items() for group in groups]
WIDTHS = (('cifar10', 'C4', range(20, 26), 25, range(3)),
          ('pathmnist', 'D4', range(10, 18), 15, range(1, 4)))
WIDTH_CASES = [(dataset, group, pair, width)
               for dataset, group, widths, paper_width, pairs in WIDTHS
               for width in widths for pair in (range(5) if width == paper_width else pairs)]
PAPER_CASES = [(dataset, group, pair, None)
               for dataset, group in SETTINGS for pair in range(5)]
WIDTH_METHODS = ('ensemble', 'equiv_align_avg', 'zipit_project', 'zipit_fit_project',
                 'equizipit', 'equizipit_fit')
SCALAR_METHODS = ('zipit', 'zipit_fit', 'equizipit', 'equizipit_fit')


def paper_width(dataset, group):
    config = read(config_path(dataset, group))
    if dataset == 'cifar10':
        return config['architecture']['fields'][0]
    if dataset == 'pathmnist':
        return config['architecture'][group][0]
    return config['model']['fields'][0]


def source_path(root, dataset, group, pair, width=None):
    width = width if width is not None else paper_width(dataset, group)
    setting = root / 'specialists' / dataset / group / f'fields_{width}'
    return setting if dataset == 'cifar10' else setting / f'pair_{pair}'


def depth_paths(root, dataset, group, pair, width, depth):
    base = root / 'merges' / dataset / group / f'fields_{width}' / f'pair_{pair}'
    directory = base / group if dataset == 'pathmnist' else base
    return base, directory / f'blocks_{depth}'


def run_merge(root, dataset, group, pair, width, depth, methods=None):
    from merging.workflow import run

    source = source_path(root, dataset, group, pair, width)
    base, validation = depth_paths(root, dataset, group, pair, width, depth)
    output = base if dataset == 'pathmnist' else validation
    run(SimpleNamespace(dataset=dataset, group=group, pair=pair, source=source,
                        output=output, depth=depth, method=methods, archive=None, device='cuda'))
    return source, base, validation


def test_folder(root, experiment, dataset, group, pair, depth):
    return root / experiment / dataset / group / f'pair_{pair}' / f'blocks_{depth}'


def evaluate(root, experiment, dataset, group, pair, source, base, validation, depth):
    if dataset == 'modelnet40':
        from evaluation.modelnet40_test import evaluate, prepare

        cache = root / 'test_cache' / 'modelnet40'
        # The cache is shared across jobs. A lock prevents concurrent cache writes.
        import fcntl
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / '.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (cache / 'ready.json').exists():
                prepare(source, ARCHIVES[dataset], cache, workers=8)
        evaluate(source, validation, cache, test_folder(root, experiment, dataset, group, pair, depth),
                 all_actions=experiment == 'scalar',
                 methods=SCALAR_METHODS if experiment == 'scalar' else None)
    else:
        from evaluation.planar_test import evaluate

        evaluate(dataset, group, pair, source, base, root / experiment, direct_paths=True,
                 selected_depth=depth, all_actions=experiment == 'scalar',
                 methods=SCALAR_METHODS if experiment == 'scalar' else None)


def matching(root, dataset, group, pair, source, validation, depth):
    from training.workflow import initialize

    initialize()
    output = test_folder(root, 'matching', dataset, group, pair, depth)
    output.mkdir(parents=True, exist_ok=True)
    test = test_folder(root, 'main', dataset, group, pair, depth)
    case = dict(dataset=dataset, group=group, pair=pair, source=str(source),
                fields=[paper_width(dataset, group) * 2**i for i in range(3)],
                standing=str(validation.parent if dataset == 'pathmnist' else validation),
                validation=str(validation), validation_results=str(validation / 'results.json'),
                test_results=str(test / 'results.json'), depth=depth,
                test_cache=str(root / 'test_cache' / 'modelnet40'),
                references={method: str(test / f'{method}.json') for method in SCALAR_METHODS})
    module = import_module(f'evaluation.matching.{dataset}')
    if dataset == 'cifar10':
        module.evaluate(case, output)
        return
    rows = [dict(row, dataset=dataset, group=group, pair=pair, split='test')
            for row in module.evaluate(case, read)]
    if len(rows) != 4:
        raise ValueError('Expected two matching criteria, each with and without fitting')
    write(output / 'results.json', rows)


def run_case(root, experiment, index):
    dataset, group, pair, width = (WIDTH_CASES if experiment == 'width' else PAPER_CASES)[index]
    width = width or paper_width(dataset, group)
    partial, full = (2, 6) if dataset == 'modelnet40' else (3, 9)
    if experiment == 'main' and dataset == 'pathmnist':
        # PathMNIST records the sharing depths in one calibration protocol.
        from merging.workflow import run

        source = source_path(root, dataset, group, pair, width)
        base, _ = depth_paths(root, dataset, group, pair, width, full)
        run(SimpleNamespace(dataset=dataset, group=group, pair=pair, source=source,
                            output=base, depth=None, method=None, archive=None, device='cuda'))
    for depth in (partial, full) if experiment == 'main' else (full,):
        source = source_path(root, dataset, group, pair, width)
        base, validation = depth_paths(root, dataset, group, pair, width, depth)
        new_width = experiment == 'width' and width != paper_width(dataset, group)
        if new_width or (experiment == 'main' and dataset != 'pathmnist'):
            source, base, validation = run_merge(
                root, dataset, group, pair, width, depth, WIDTH_METHODS if new_width else None)
        if experiment in ('main', 'scalar'):
            evaluate(root, experiment, dataset, group, pair, source, base, validation, depth)
        elif experiment == 'matching':
            matching(root, dataset, group, pair, source, validation, depth)
        elif not (validation / 'complete.json').exists():
            raise FileNotFoundError(f'Complete the main comparison first: {validation}')


def summarize(root, experiment):
    if experiment in ('fitting', 'symmetry'):
        summarize_probe(root, experiment)
        return
    cases = WIDTH_CASES if experiment == 'width' else PAPER_CASES
    samples = defaultdict(list)
    for dataset, group, pair, width in cases:
        width = width or paper_width(dataset, group)
        partial, full = (2, 6) if dataset == 'modelnet40' else (3, 9)
        for depth in (partial, full) if experiment == 'main' else (full,):
            directory = test_folder(root, experiment, dataset, group, pair, depth)
            if experiment == 'width':
                _, directory = depth_paths(root, dataset, group, pair, width, depth)
            rows = read(directory / 'results.json')
            for row in rows:
                if row.get('status') == 'not_applicable':
                    continue
                if row.get('status') == 'failed':
                    raise ValueError(f'Incomplete result for {row["method"]}: {directory}')
                method = row['method'] if experiment != 'matching' else (
                    row['criterion'] + ('_fit' if row['fit'] else ''))
                if experiment == 'width' and method not in WIDTH_METHODS:
                    continue
                values = {key: row.get(key) for key in ('mean_task_accuracy', 'joint_accuracy',
                           'calibration_error', 'heldout_error', 'test_probe_hidden_relative_rms',
                           'test_probe_logit_invariance_max_abs', 'flops')}
                if isinstance(values['flops'], dict):
                    values['flops'] = values['flops']['total']
                if transformed := row.get('transformed'):
                    values.update({f'action_{key}' if not key.startswith('all_actions_') else key: value
                                   for key, value in transformed.items()
                                   if isinstance(value, (int, float))})
                for key, value in values.items():
                    if value is not None:
                        samples[dataset, group, width, depth, method, key].append(value)
    output = root / f'{experiment}.csv'
    with output.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('dataset', 'group', 'first_stage_fields', 'shared_blocks', 'method',
                         'metric', 'pairs', 'mean', 'sample_sd', 'maximum'))
        for identity, values in sorted(samples.items()):
            writer.writerow((*identity, len(values), mean(values),
                             stdev(values) if len(values) > 1 else '', max(values)))
    print(output)


def summarize_probe(root, experiment):
    """Report the full-sharing fitting ablation or symmetry diagnostics."""
    from merging.baselines import STRUCTURED
    from evaluation.reconstruction import fit_error

    groups = defaultdict(list)
    for dataset, group, pair, _ in PAPER_CASES:
        depth = 6 if dataset == 'modelnet40' else 9
        width = paper_width(dataset, group)
        directory = test_folder(root, 'main', dataset, group, pair, depth)
        rows = {row['method']: row for row in read(directory / 'results.json')}
        if experiment == 'symmetry':
            eligible = STRUCTURED.difference(('source_a', 'source_b'))
            for method in sorted(eligible):
                row = rows[method]
                groups[dataset, group, method].append(
                    (row['test_probe_hidden_relative_rms'], row['test_probe_logit_invariance_max_abs']))
        else:
            before, after = ('equizipit', 'equizipit_fit')
            errors = [fit_error(root, dataset, group, pair, width, depth, method)
                      for method in (before, after)]
            change = rows[after]['joint_accuracy'] - rows[before]['joint_accuracy']
            groups[dataset, group].append((*errors, change))
    output = root / f'{experiment}.csv'
    with output.open('w', newline='') as file:
        writer = csv.writer(file)
        if experiment == 'symmetry':
            writer.writerow(('dataset', 'group', 'all_max_hidden_relative_rms',
                             'all_max_logit_error', 'fitted_max_hidden_relative_rms',
                             'fitted_max_logit_error'))
            for dataset, group in SETTINGS:
                relevant = [values for (data, name, _), values in groups.items()
                            if (data, name) == (dataset, group)]
                merged = [value for values in relevant for value in values]
                fitted = groups[dataset, group, 'equizipit_fit']
                writer.writerow((dataset, group, *map(max, zip(*merged)), *map(max, zip(*fitted))))
        else:
            writer.writerow(('dataset', 'group', 'unfitted_reconstruction', 'fitted_reconstruction',
                             'joint_accuracy_change', 'joint_accuracy_change_sd'))
            for key, values in sorted(groups.items()):
                writer.writerow((*key, *map(mean, zip(*values)), stdev(value[2] for value in values)))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('main', 'scalar', 'width', 'matching', 'symmetry', 'fitting'))
    parser.add_argument('root', type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--index', type=int)
    operation.add_argument('--summary', action='store_true')
    operation.add_argument('--list', action='store_true')
    args = parser.parse_args()
    cases = WIDTH_CASES if args.experiment == 'width' else PAPER_CASES
    if args.list:
        for index, case in enumerate(cases):
            print(index, *case)
    elif args.summary:
        summarize(args.root, args.experiment)
    elif args.experiment in ('fitting', 'symmetry'):
        parser.error('This report uses the main experiment outputs. Choose --summary.')
    elif 0 <= args.index < len(cases):
        run_case(args.root.resolve(), args.experiment, args.index)
    else:
        parser.error(f'Expected index from 0 to {len(cases) - 1}')


if __name__ == '__main__':
    main()
