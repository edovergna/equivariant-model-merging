"""Create validation-only tables and accuracy/FLOP curves from a frozen campaign."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

NAMES={'official_scalar':'Scalar ZipIt','scalar_fit_full':'Scalar ZipIt + fitting',
       'regular_equal':'Equivariant','regular_full':'Equivariant + fitting'}


def formatted(values, percent=False, scientific=False):
    if not values or any(value is None for value in values): return '--'
    factor=100 if percent else 1
    mean=statistics.mean(values)*factor
    std=statistics.stdev(values)*factor if len(values)>1 else 0
    if scientific and mean!=0:
        exponent=math.floor(math.log10(abs(mean))); scale=10**exponent
        return rf'$( {mean/scale:.2f} {{\scriptscriptstyle\pm {std/scale:.2f}}})\times 10^{{{exponent}}}$'
    return rf'${mean:.2f}{{\scriptscriptstyle\pm {std:.2f}}}$'


def run(root):
    destination=root/'report';destination.mkdir(exist_ok=True)
    status={};flat=[]
    for cohort in ('ordinary','C4','D4'):
        directory=root/cohort;config=json.loads((directory/'config.json').read_text())
        sources=[];rows=[];missing=[]
        for pair in range(5):
            p=directory/'maps'/f'pair_{pair}'/'source_results.json'
            if p.exists(): sources.append(dict(json.loads(p.read_text()),pair=pair))
            else: missing.append(f'source pair {pair}')
            for depth in range(3,10):
                path=directory/'merges'/f'pair_{pair}'/f'blocks_{depth}'/'results.json'
                if path.exists(): rows.extend(json.loads(path.read_text()))
                else: missing.append(f'pair {pair} depth {depth}')
        status[cohort]=dict(complete=not missing,missing=missing,rows=len(rows))
        for row in rows:
            assert row['test_evaluated'] is False and row['strict_reload']
            flat.append(dict(cohort=cohort,method=row['method'],pair=row['pair'],blocks=row['shared_blocks'],
                joint_accuracy=100*row['joint_accuracy'],mean_task_accuracy=100*row['mean_task_accuracy'],
                task_a_accuracy=100*row['task_a_accuracy'],task_b_accuracy=100*row['task_b_accuracy'],
                gflops=row['flops']/1e9,output_invariance=row['mean_invariance_error'],
                hidden_equivariance=row['hidden_equivariance']['relative_rms']))
        if missing: continue
        selected=[]
        def table_row(label,depth,local,source=False):
            fields=[label,str(depth),f"{statistics.mean(r['flops'] for r in local)/1e9:.2f}"]
            for metric in ('joint_accuracy','mean_task_accuracy','task_a_accuracy','task_b_accuracy'):
                fields.append(formatted([r[metric] for r in local],percent=True))
            fields.append(formatted([r['mean_invariance_error'] for r in local],scientific=True))
            hidden=[]
            for r in local:
                value=r.get('hidden_equivariance')
                hidden.append(None if value is None else max(v['relative_rms'] for v in value) if source else value['relative_rms'])
            fields.append(formatted(hidden,scientific=True))
            return ' & '.join(fields)+r' \\'
        lines=[r'\begin{table*}[t]',r'\centering',r'\small',
            r'\begin{tabular}{lrrrrrrrr}',r'\toprule',
            r'Method & Blocks & GFLOPs & Joint (\%) & Avg. (\%) & Task A (\%) & Task B (\%) & Output inv. & Hidden equiv. \\',r'\midrule',
            table_row('Unmerged source pair',0,sources,True),r'\midrule']
        for method in config['merging']['methods']:
            local=[r for r in rows if r['method']==method and r['shared_blocks']==9]
            assert len(local)==5 and len({r['pair'] for r in local})==5
            lines.append(table_row(NAMES[method],9,local))
        method='scalar_fit_full' if cohort=='ordinary' else 'regular_full'
        candidates=[]
        for depth in range(3,9):
            local=[r for r in rows if r['method']==method and r['shared_blocks']==depth]
            if len(local)==5 and all(r['flops']<=.75*next(s['flops'] for s in sources if s['pair']==r['pair']) for r in local):
                candidates.append((statistics.mean(r['joint_accuracy'] for r in local),depth,local))
        if candidates:
            _,depth,local=max(candidates,key=lambda item:(item[0],item[1]))
            lines.extend([r'\midrule',table_row(NAMES[method]+' (partial)',depth,local)])
            selected=dict(method=method,shared_blocks=depth,criterion='maximum mean validation joint accuracy; >=25% FLOP saving for every pair')
        lines.extend([r'\bottomrule',r'\end{tabular}',
          rf'\caption{{{cohort}: CIFAR-10 validation results over five independently initialized source pairs. '
          rf'Mean and sample standard deviation; primary accuracy uses identity views. '
          rf'Each source has {config["source_parameters"]:,} learned parameters. '
          r'FLOPs count convolution and matrix multiplication for one image and both heads, with two operations per multiply-add. '
          r'Partial depth is selected on validation data under at least 25\% compute savings. '
          r'Hidden errors on scalar merges are canonical-action diagnostics; ordinary hidden equivariance is not defined.}',
          rf'\label{{tab:cifar-{cohort.lower()}}}',r'\end{table*}'])
        (destination/f'{cohort}.tex').write_text('\n'.join(lines)+'\n')
        status[cohort]['selected_partial']=selected
    (destination/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    if flat:
        with (destination/'all_depths.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,cohort in zip(axes,('ordinary','C4','D4')):
            for method,label in NAMES.items():
                points=[]
                for depth in range(3,10):
                    local=[r for r in flat if r['cohort']==cohort and r['method']==method and r['blocks']==depth]
                    if len(local)!=5:continue
                    points.append((statistics.mean(r['gflops'] for r in local),statistics.mean(r['joint_accuracy'] for r in local),
                                   statistics.stdev(r['joint_accuracy'] for r in local),depth))
                if points:
                    points.sort();x,y,e,d=zip(*points);ax.errorbar(x,y,yerr=e,marker='o',capsize=2,label=label)
            ax.set_title(cohort);ax.set_xlabel('GFLOPs / image (both tasks)');ax.grid(alpha=.2)
        axes[0].set_ylabel('Joint validation accuracy (%)');axes[-1].legend(fontsize=7)
        fig.tight_layout();fig.savefig(destination/'accuracy_flops.pdf');fig.savefig(destination/'accuracy_flops.png',dpi=180)
        plt.close(fig)
    print(json.dumps(status,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();run(a.root)
