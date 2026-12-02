"""Summarize matched score contrasts and their interaction with group closure."""
import argparse
import json
import statistics
from pathlib import Path


def describe(values):
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values) > 1 else None,
                positive=sum(value > 0 for value in values), negative=sum(value < 0 for value in values),
                by_pair=values)


def summarize(root):
    result = {}
    for cohort in ('C4', 'D4'):
        pairs = {}
        for pair in range(5):
            path = root / cohort / f'pair_{pair}' / 'results.json'
            if not path.exists():
                continue
            rows = json.loads(path.read_text())
            assert len(rows) == 8 and all(
                row['cohort'] == cohort and row['pair'] == pair and not row['test_evaluated']
                for row in rows
            )
            assert len({tuple(sorted(row['source_sha256'].items())) for row in rows}) == 1
            pairs[pair] = {(row['family'], row['criterion'], row['fit']): row for row in rows}

        cohort_results = dict(pairs=list(pairs), complete=len(pairs) == 5, contrasts={})
        for fit in ('mean_copy', 'fitted'):
            measures = {
                'joint_accuracy_pp': lambda row: 100 * row['joint_accuracy'],
                'mean_task_accuracy_pp': lambda row: 100 * row['mean_task_accuracy'],
                'heldout_error_pp': lambda row: 100 * statistics.mean(row['heldout_relative_raw_error']),
            }
            contrasts = {}
            for metric, measure in measures.items():
                deltas = {family: [] for family in ('regular', 'scalar')}
                for rows in pairs.values():
                    for family, values in deltas.items():
                        values.append(measure(rows[family, 'ward', fit])
                                      - measure(rows[family, 'average_pearson', fit]))
                if pairs:
                    deltas['regular_minus_scalar'] = [
                        regular - scalar for regular, scalar in zip(deltas['regular'], deltas['scalar'])
                    ]
                    contrasts[metric] = {name: describe(values) for name, values in deltas.items()}
            cohort_results['contrasts'][fit] = contrasts
        result[cohort] = cohort_results
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2, allow_nan=False))
