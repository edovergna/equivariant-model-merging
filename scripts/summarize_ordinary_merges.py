"""Summarize the frozen pilot conditions and verify saved prediction metrics."""
import argparse
import json
import csv
import statistics
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--launch',type=Path,required=True);a=p.parse_args()
rows=[]
for pair in (0,1):
    root=a.launch/'merges'/f'pair_{pair}'
    assert json.loads((root/'complete.json').read_text())['rows']==18
    results=json.loads((root/'results.json').read_text())
    assert len({(r['method'],r['shared_blocks']) for r in results})==18
    duplicates=json.loads((root/'automatic_duplicate.json').read_text())['rows']
    for row in results:
        pred=torch.load(root/f"block{row['shared_blocks']}_{row['method']}"/'predictions.pt',weights_only=True)
        z,y=pred['logits'],pred['labels'];assert len(y)==5000
        for task,key in enumerate(('task_a_accuracy','task_b_accuracy')):
            mask=y//5==task
            accuracy=float((z[mask,task*5:(task+1)*5].argmax(-1)==y[mask]%5).float().mean())
            assert abs(accuracy-row[key])<1e-8
        assert abs(float((z.argmax(-1)==y).float().mean())-row['joint_accuracy'])<1e-8
        rows.append(dict(pair=pair,**row,automatic_duplicate_passed=next(r['passed'] for r in duplicates if r['shared_blocks']==row['shared_blocks'])))
out=a.launch/'merge_summary';out.mkdir(exist_ok=False)
with (out/'curves.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
methods=['zipit']+[f'fit_{r:.0e}' for r in (1e-6,1e-5,1e-4,1e-3,1e-2)]
lines=['# Ordinary ResNet-20 x4 pilot merging','', 'Pairs 0/1. Identity-view development validation; test unused. Percent mean ± sample SD. Default ridge 1e-4.','', '| Blocks | Method | FLOPs G | Joint | A | B | Avg | Invariance MSE | Δ Avg vs ZipIt (pp) |','|---|---|---|---|---|---|---|---|---|']
for depth in (3,6,9):
    for method in methods:
        group=[r for r in rows if r['shared_blocks']==depth and r['method']==method]
        def metric(k,scale=100):
            v=[r[k]*scale for r in group];return f'{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}'
        changes=[100*(r['mean_task_accuracy']-next(x['mean_task_accuracy'] for x in rows if x['pair']==r['pair'] and x['method']=='zipit' and x['shared_blocks']==depth)) for r in group]
        flag='†' if not all(r['automatic_duplicate_passed'] for r in group) else ''
        lines.append(f"| {depth} | {method}{flag} | {statistics.mean(r['flops'] for r in group)/1e9:.3f} | {metric('joint_accuracy')} | {metric('task_a_accuracy')} | {metric('task_b_accuracy')} | {metric('mean_task_accuracy')} | {statistics.mean(r['invariance_error'] for r in group):.3e} | {statistics.mean(changes):+.2f} |")
lines+=['','† Initial-partition mean/copy automatic duplicate diagnostic failed in at least one pair. Required uncompressed/oracle and strict reload gates are separate.','', 'Source references: ../merges/pair_{0,1}/source_results.json. Per-interface raw held-out reconstruction: ../merges/pair_{0,1}/reconstruction.json.']
(out/'report.md').write_text('\n'.join(lines)+'\n')
(out/'complete.json').write_text(json.dumps(dict(passed=True,rows=36,pairs=2,saved_prediction_accuracy_verified=True,test_evaluated=False),indent=2)+'\n')
