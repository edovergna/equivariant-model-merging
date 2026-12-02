"""Verify and summarize the completed standing CIFAR validation comparison."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from common.evaluation_baselines import complete_rows
from common.runtime import write_json


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify_snapshots(root, launch):
    for file, expected in launch['snapshots'].items():
        if sha256(root / file) != expected:
            raise ValueError(f'Frozen source snapshot differs: {file}')
def summarize(root, launch=None):
    if launch is None:
        launch = read(root / 'jobs.json')
        verify_snapshots(root, launch)
    cases, reference_hashes = {}, None
    for depth in launch['depths']:
        directory = root / f'blocks_{depth}'
        if not read(directory / 'complete.json')['passed']:
            raise ValueError(f'Evaluation did not pass at depth {depth}')
        rows = read(directory / 'results.json')
        if not complete_rows(rows):
            raise ValueError(f'Required rows incomplete at depth {depth}')
        protocol = read(directory / 'protocol.json')
        if reference_hashes is None:
            reference_hashes = protocol['source_sha256']
        if protocol['source_sha256'] != reference_hashes:
            raise ValueError('The depth comparisons use different source checkpoints')
        index = {row['method']: row for row in rows}
        for row in rows:
            method = row['method']
            if row['split'] != 'validation' or row['test_evaluated']:
                raise ValueError('Expected development validation only')
            if row['status'] != 'complete':
                continue
            if row['source_sha256'] != reference_hashes:
                raise ValueError(f'Source hash differs for {method}')
            hashes = [(directory / f'{method}_predictions.pt', row['prediction_sha256'])]
            if row['checkpoint_sha256']:
                hashes.append((directory / f'{method}.pt', row['checkpoint_sha256']))
            for file, expected in hashes:
                if sha256(file) != expected:
                    raise ValueError(f'Artifact hash differs: {file}')
            predecessor = row['predecessor']
            if predecessor and predecessor['checkpoint_sha256'] != index[predecessor['method']]['checkpoint_sha256']:
                raise ValueError(f'Incorrect projection predecessor for {method}')
        cases[str(depth)] = [{
            'method': row['method'], 'status': row['status'],
            **({'reason': row['reason']} if row['status'] != 'complete' else {
                'mean_task_accuracy': row['mean_task_accuracy'], 'joint_accuracy': row['joint_accuracy'],
                'hidden_max_relative_rms': row['hidden_equivariance']['max_relative_rms'],
                'probability_invariance_mse': row['probability_invariance_mse'],
                'flops': row['resources']['flops'], 'latency_ms': row['resources']['latency']['wall_ms'],
            })
        } for row in rows]
    return dict(pair=launch['pair'], width_ratio=launch['width_ratio'], split='validation',
                source_sha256=reference_hashes, depth_results=cases, test_evaluated=False)


def summarize_campaign(root, launch):
    verify_snapshots(root, launch)
    depths, pairs = launch['depths'], launch['pairs']
    groups = {}
    inputs = {}
    table = ['# CIFAR-10 standing validation baselines', '',
             'Mean ± sample SD across the same five training pairs per group. '
             'Task-aware accuracy gives equal weight to the two task accuracies. '
             'Joint accuracy uses the archived within-head softmax rule.', '']
    reference = None
    for group in launch['groups']:
        per_pair = {}
        for pair in pairs:
            path = root/'cases'/group/f'pair_{pair}'
            per_pair[pair] = summarize(path, dict(pair=pair, depths=depths, width_ratio=launch['width_ratio']))
            for depth in depths:
                case = path/f'blocks_{depth}'
                protocol = read(case/'protocol.json')
                if (protocol['group'] != group or protocol['pair'] != pair or
                        protocol['shared_blocks'] != depth or protocol['test_evaluated']):
                    raise ValueError(f'Unexpected validation protocol in {case}')
                controls = {key: protocol[key] for key in ('split','calibration_ids','normalization_ids',
                                                           'primary','width_ratio')}
                if reference is None:
                    reference = controls
                if controls != reference:
                    raise ValueError(f'Validation controls differ in {case}')
                file = case/'results.json'
                inputs[str(file.relative_to(root))] = sha256(file)
        if len({tuple(sorted(x['source_sha256'].items())) for x in per_pair.values()}) != len(pairs):
            raise ValueError(f'Repeated source pairs in {group}')
        depths_summary = {}
        for depth in depths:
            cases = [per_pair[p]['depth_results'][str(depth)] for p in pairs]
            if any([r['method'] for r in case] != [r['method'] for r in cases[0]] for case in cases):
                raise ValueError(f'Method sets disagree for {group} depth {depth}')
            table += [f'## {group}, {depth} shared blocks', '',
                      '| Method | Task-aware accuracy (%) | Joint accuracy (%) | GFLOPs | Worst hidden relative RMS |',
                      '|---|---:|---:|---:|---:|']
            rows = []
            for repeated in zip(*cases):
                method, status = repeated[0]['method'], repeated[0]['status']
                if any(row['status'] != status for row in repeated):
                    raise ValueError(f'Inconsistent status for {method} in {group} depth {depth}')
                row = dict(method=method,status=status)
                if status == 'complete':
                    row['n'] = len(repeated)
                    for key in ('mean_task_accuracy','joint_accuracy','flops','latency_ms'):
                        values = [r[key] for r in repeated]
                        if values[0] is not None:
                            row[key] = dict(mean=mean(values), sample_sd=stdev(values), per_pair=values)
                    hidden = max(x['hidden_max_relative_rms'] for x in repeated)
                    row['worst_hidden_relative_rms'] = hidden
                    row['worst_probability_invariance_mse'] = max(x['probability_invariance_mse'] for x in repeated)
                    def percent(key):
                        metric = row.get(key)
                        return f"{100*metric['mean']:.2f} ± {100*metric['sample_sd']:.2f}" if metric else 'N/A'
                    fields = (percent('mean_task_accuracy'), percent('joint_accuracy'),
                              f"{row['flops']['mean']/1e9:.2f}", f'{hidden:.2e}')
                else:
                    row['reason'] = repeated[0]['reason']
                    fields = ('N/A',) * 4
                table.append('| ' + ' | '.join((method, *fields)) + ' |')
                rows.append(row)
            table.append('')
            depths_summary[str(depth)] = rows
        groups[group] = dict(per_pair=per_pair, depth_results=depths_summary)
    return dict(split='validation',test_evaluated=False,pairs=pairs,depths=depths,
                groups=groups,inputs_sha256=inputs), '\n'.join(table) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    launch = read(args.run/'jobs.json')
    if 'groups' in launch:
        summary, table = summarize_campaign(args.run, launch)
        (args.run/'table.md').write_text(table)
        print(table)
    else:
        summary = summarize(args.run)
        print(json.dumps(summary, indent=2))
    write_json(args.run/'summary.json', summary)
