"""Verify fresh x4 comparisons and apply the frozen paired noninferiority rule."""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import artifact_path

METHODS = ('official_scalar', 'scalar_fit_full', 'ward_fit_full', 'regular_full')


def verify_predictions(root, row):
    saved = torch.load(root / 'block6' / f"{row['method']}_predictions.pt", weights_only=True, map_location='cpu')
    z, y = saved['logits'], saved['labels']
    assert z.shape == (5000, 4, 10) and y.shape == (5000,)
    assert torch.isfinite(z).all()
    accuracies = []
    for task, key in enumerate(('task_a_accuracy', 'task_b_accuracy')):
        selected = y // 5 == task
        value = (z[selected, :, task*5:(task+1)*5].argmax(-1) == (y[selected] % 5)[:, None]).double().mean().item()
        assert abs(value-row[key]) < 1e-10, (root, key)
        accuracies.append(value)
    probabilities = torch.cat([z[:, :, :5].softmax(-1), z[:, :, 5:].softmax(-1)], -1) + 2
    joint = (probabilities.argmax(-1) == y[:, None]).double().mean().item()
    assert abs(joint-row['joint_accuracy']) < 1e-10
    assert abs(statistics.mean(accuracies)-row['mean_task_accuracy']) < 1e-10
    return y


def summarize(launch):
    torch.set_num_threads(2)
    manifest = json.loads((launch/'study.json').read_text())
    criterion = manifest['criterion']
    assert criterion['pairs'] == list(range(5)) and criterion['fresh_pairs_reported_separately'] == [2, 3, 4]
    assert criterion['tolerance_pp'] == 2 and criterion['depth'] == 6
    rows, sources, config_ref, indices_ref, labels_ref = [], set(), None, None, None
    expected = {(m,d,'baseline') for m in METHODS for d in range(1,7)} | {(m,6,'transported_full_downstream') for m in METHODS} | {(f'model_{task}',None,'source') for task in ('a','b')}
    for entry in manifest['entries']:
        root = artifact_path(entry['directory'])
        complete = json.loads((root/'complete.json').read_text())
        protocol = json.loads((root/'protocol.json').read_text())
        result = json.loads((root/'results.json').read_text())
        assert complete['all_passed'] and not complete['check_only'] and not complete['test_evaluated']
        assert complete['all_depths'] and complete['matched_matchers']
        assert protocol['replicate'] == entry['pair']
        assert len(result) == 30 and {(r['method'],r['shared_blocks'],r.get('normalization_condition','source')) for r in result} == expected
        config = json.loads(json.dumps(protocol['config']))
        del config['training']['seeds']
        if config_ref is None:
            config_ref, indices_ref = config, protocol['calibration_indices']
        assert config == config_ref and protocol['calibration_indices'] == indices_ref
        for source in protocol['sources']:
            path = artifact_path(source['checkpoint'])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == source['sha256'] and digest not in sources
            sources.add(digest)
        for row in result:
            if row['shared_blocks'] != 6 or row.get('normalization_condition') != 'baseline':
                continue
            labels = verify_predictions(root, row)
            if labels_ref is None:
                labels_ref = labels
            assert torch.equal(labels, labels_ref)
            if row['method'] == 'regular_full':
                assert row['hidden_equivariance']['relative_rms'] < 2e-5 and row['mean_invariance_error'] < 1e-8
            rows.append(dict(row, pair=entry['pair']))
    assert len(rows) == 20 and len(sources) == 10
    deltas = []
    for pair in range(5):
        eq = next(r for r in rows if r['pair'] == pair and r['method'] == 'regular_full')
        scalar = next(r for r in rows if r['pair'] == pair and r['method'] == 'scalar_fit_full')
        deltas.append(dict(pair=pair, difference_pp=100*(eq['mean_task_accuracy']-scalar['mean_task_accuracy'])))
    def interval(values):
        mean, sd, n = statistics.mean(values), statistics.stdev(values), len(values)
        lower = mean - float(t.ppf(.95,n-1))*sd/math.sqrt(n)
        return dict(n=n,mean_pp=mean,sample_sd_pp=sd,one_sided_95_lower_pp=lower)
    full = interval([r['difference_pp'] for r in deltas])
    fresh = interval([r['difference_pp'] for r in deltas if r['pair'] >= 2])
    passed = full['one_sided_95_lower_pp'] > -criterion['tolerance_pp']
    out = launch/'summary'
    out.mkdir(exist_ok=False)
    payload = dict(rows=rows,paired_differences=deltas,all_five=full,fresh_three=fresh,criterion_met=passed,criterion=criterion,test_evaluated=False)
    (out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines = ['# Width-4 replication', '', 'Six shared blocks; baseline normalization; four-action validation. Mean ± sample SD. Test unused.', '', '| Cohort | Method | Task average % | Joint % |', '|---|---|---:|---:|']
    for label,pairs in [('All five',range(5)),('Fresh three',range(2,5))]:
        for method in METHODS:
            group=[r for r in rows if r['pair'] in pairs and r['method']==method]
            def fmt(key):
                values=[100*r[key] for r in group]
                return f'{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}'
            lines.append(f"| {label} | {method} | {fmt('mean_task_accuracy')} | {fmt('joint_accuracy')} |")
    lines += ['', 'Eq minus fitted scalar ZipIt, task-average percentage points:', '']
    lines += [f"- Pair {r['pair']}: {r['difference_pp']:+.3f} pp" for r in deltas]
    lines += ['',f"All-five one-sided 95% lower bound: {full['one_sided_95_lower_pp']:+.3f} pp; criterion > -2 pp: {'met' if passed else 'not met (insufficient evidence)' }.",f"Fresh-three mean difference: {fresh['mean_pp']:+.3f} pp; lower bound: {fresh['one_sided_95_lower_pp']:+.3f} pp.", '', 'The margin was informed by the original two-pair pilot. This is a noninferiority criterion, not equivalence; the interval describes seed variation on one fixed split.']
    failed=[(r['pair'],r['method']) for r in rows if not r.get('partition_duplicate_diagnostic',{}).get('mean_copy_recovery_passed',True)]
    lines += ['',f'Failed initial-partition duplicate diagnostics (pair, method): {failed}. These are distinct from required source/transport/reload gates.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    (out/'complete.json').write_text(json.dumps(dict(passed=True,criterion_met=passed,pairs=5,rows=20,source_hashes_verified=10,prediction_accuracies_verified=True,test_evaluated=False),indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    summarize(parser.parse_args().launch)
