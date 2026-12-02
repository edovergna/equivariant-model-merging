"""Write paper tables from five frozen test-result files per dataset/group setting.

The manifest is a JSON object mapping setting names to five results.json paths
listed in pair order. Each path is relative to the manifest or absolute.
"""
import argparse
from pathlib import Path
from statistics import mean, stdev

from evaluation.planar_test import LABELS, read

REPORT_ORDER = (
    'source_a', 'source_b', 'ensemble', 'weight_avg', 'equiv_align_avg',
    'zipit_project', 'zipit_fit_project', 'equizipit', 'equizipit_fit',
    'zipit', 'zipit_fit',
)
METRICS = (
    ('FLOPs, average accuracy and joint accuracy',
     (('flops', 1e-9, 'GFLOPs'), ('mean_task_accuracy', 100, 'Avg. Acc. (%)'),
      ('joint_accuracy', 100, 'Joint Acc. (%)'))),
    ('Hidden equivariance and output invariance',
     (('test_probe_hidden_relative_rms', 1, 'Hidden max relative RMS'),
      ('test_probe_logit_invariance_max_abs', 1, 'Output max absolute logit change'))),
    ('Random group actions',
     (('transformed.mean_task_accuracy', 100, 'Avg. Acc. (%)'),
      ('transformed.joint_accuracy', 100, 'Joint Acc. (%)'))),
)


def load_setting(root, paths):
    if len(paths) != 5:
        raise ValueError('Each setting must provide five results files in pair order')
    outputs = [root / relative for relative in paths]
    if len({path.resolve() for path in outputs}) != 5:
        raise ValueError('Each setting must provide five distinct test result files')
    cases = []
    fingerprints = set()
    for pair, path in enumerate(outputs):
        gate = read(path.parent / 'complete.json')
        data = read(path)
        case = {row['method']: row for row in data}
        if len(data) != len(LABELS) or set(case) != set(LABELS):
            raise ValueError(f'Incomplete baseline set in {path}')
        if not gate['passed'] or any(row['split'] != 'test' for row in data):
            raise ValueError(f'Expected official test results in {path}')
        ensemble = case['ensemble']
        if 'pair' in ensemble and ensemble['pair'] != pair:
            raise ValueError(f'Pair order differs in {path}')
        hashes = ensemble.get('source_sha256')
        if hashes is None:
            hashes = read(path.parent / 'protocol.json')['source_sha256']
        fingerprints.add(tuple(sorted(hashes.values() if isinstance(hashes, dict) else hashes)))
        cases.append(case)
    if len(fingerprints) != 5:
        raise ValueError('Repeated source pairs in setting')
    return cases


def value(row, key):
    for part in key.split('.'):
        if not isinstance(row, dict):
            return None
        row = row.get(part)
    return row


def display(rows, key, scale):
    failures = sum(row['status'] == 'failed' for row in rows)
    if failures:
        return f'Failed {failures}/5'
    values = [value(row, key) for row in rows]
    if any(v is None for v in values):
        return '—'
    scaled = [v * scale for v in values]
    if 'probe' in key:
        return f'{max(scaled):.2e}'
    if key == 'flops':
        return f'{mean(scaled):.2f}'
    return f'{mean(scaled):.2f} ± {stdev(scaled):.2f}'


def report(manifest, output):
    settings = {name: load_setting(manifest.parent, paths) for name, paths in read(manifest).items()}
    text = ['# Paper evaluation tables', '',
            'Five source pairs per setting. Accuracy is mean ± sample SD across pairs. '
            'Symmetry errors are the worst measured probe values across pairs.', '']
    for title, metrics in METRICS:
        if title == 'Random group actions' and not any(
            row.get('transformed') for cases in settings.values() for case in cases for row in case.values()
        ):
            continue
        text.extend([f'## {title}', '',
                     '| Setting | Method | ' + ' | '.join(label for _, _, label in metrics) + ' |',
                     '|---|---|' + '---:|' * len(metrics)])
        for name, cases in settings.items():
            for method in REPORT_ORDER:
                rows = [case[method] for case in cases]
                label = LABELS[method]
                if method == 'zipit':
                    text.append('| ' + ' | '.join([name, '**Unconstrained scalar ZipIt**',
                                                    *[''] * len(metrics)]) + ' |')
                cells = [display(rows, key, scale) for key, scale, _ in metrics]
                text.append('| ' + ' | '.join([name, label, *cells]) + ' |')
        text.append('')
    output.write_text('\n'.join(text) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report(args.manifest, args.output)


if __name__ == '__main__':
    main()
