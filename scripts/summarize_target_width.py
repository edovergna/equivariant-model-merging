import argparse,json,csv,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--launch',type=Path,required=True);a=p.parse_args()
manifest=json.loads((a.launch/'study.json').read_text());rows=[]
for pair,entry in enumerate(manifest['entries']):
    for scale in (1,2):
        root=a.launch/f'pair_{pair}_target{scale}'
        assert json.loads((root/'complete.json').read_text())['passed']
        rows.extend(json.loads((root/'results.json').read_text()))
    previous=json.loads((Path(entry['reference'])/'results.json').read_text())
    for method in manifest['methods']:
        row=next(r for r in previous if r['method']==method and r.get('shared_blocks')==6 and r.get('normalization_condition','baseline')=='baseline')
        rows.append(dict(row,pair=pair,target_scale=4,reused=True))
assert len(rows)==24
out=a.launch/'summary';out.mkdir(exist_ok=False)
(out/'summary.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
lines=['# Fixed x4 sources, variable shared width','','Two pairs; full sharing; four-action validation; mean ± sample SD. x4 target points reused.','', '| Target | Method | Avg % | Joint % | FLOPs G | Invariance |','|---|---|---|---|---|---|']
fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
for method in manifest['methods']:
    means=[];sds=[]
    for scale in (1,2,4):
        g=[r for r in rows if r['method']==method and r['target_scale']==scale]
        def metric(key):return f'{100*statistics.mean(r[key] for r in g):.2f} ± {100*statistics.stdev(r[key] for r in g):.2f}'
        means.append(100*statistics.mean(r['mean_task_accuracy'] for r in g));sds.append(100*statistics.stdev(r['mean_task_accuracy'] for r in g))
        lines.append(f"| {scale} | {method} | {metric('mean_task_accuracy')} | {metric('joint_accuracy')} | {statistics.mean(r['inference_flops']['total'] for r in g)/1e9:.3f} | {statistics.mean(r['mean_invariance_error'] for r in g):.2e} |")
    ax.errorbar([1,2,4],means,yerr=sds,marker='o',label=method)
ax.set(xlabel='Target width relative to original x1',ylabel='Task-average accuracy (%)',xticks=[1,2,4]);ax.legend(fontsize=8)
for ext in ('png','pdf'):fig.savefig(out/f'target_width.{ext}',dpi=180)
lines+=['','The x4 official-family baseline retains its historical failed duplicate-diagnostic flags. Below source width, exact duplicate recovery is not a general requirement: even one source is compressed. Source-copy and legal-action transport controls remain required.']
(out/'report.md').write_text('\n'.join(lines)+'\n')
(out/'complete.json').write_text(json.dumps(dict(passed=True,rows=24,new_rows=16,reused_rows=8,test_evaluated=False),indent=2)+'\n')
