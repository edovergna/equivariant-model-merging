"""Measured capacity/compression grid; matched pairs 0/1, no surface interpolation."""
import argparse
import csv
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

NAMES={'official_scalar':'Scalar ZipIt','scalar_fit_full':'Scalar ZipIt + fit','ward_fit_full':'Scalar Ward + fit','regular_full':'Equivariant + fit','regular_equal':'Equivariant unfitted'}
COLORS={'official_scalar':'#888888','scalar_fit_full':'#db6d32','ward_fit_full':'#9c5b9e','regular_full':'#167c80','regular_equal':'#4977b6'}

def main(output,ablation=None):
    base=json.loads(Path('results/cifar10_width_launch_20261109T165619Z/summary/summary.json').read_text())['rows']
    target=json.loads(Path('results/target_width_retry_20261111T165138Z/summary/summary.json').read_text())['rows']
    counts={w:next(r['native_source_parameters'] for r in base if r['width']==w) for w in (1,2,4)}
    rows=[]
    for r in base:
        if r['replicate'] in (0,1) and r['shared_blocks']==6 and r.get('normalization_condition')=='baseline':
            rows.append(dict(method=r['method'],pair=r['replicate'],source_width=r['width'],target_width=r['width'],joint_accuracy=r['joint_accuracy']))
    for r in target:
        if r['target_scale'] in (1,2):
            rows.append(dict(method=r['method'],pair=r['pair'],source_width=4,target_width=r['target_scale'],joint_accuracy=r['joint_accuracy']))
    if ablation:
        data=json.loads((ablation/'summary/summary.json').read_text())['rows']
        rows += [dict(method=r['method'],pair=r['pair'],source_width=r['source_width'],target_width=r['target_width'],joint_accuracy=r['joint_accuracy']) for r in data if r['method']=='regular_equal' and r['pair'] in (0,1)]
    points=[]
    keys=sorted({(r['method'],r['source_width'],r['target_width']) for r in rows})
    for method,s,t in keys:
        selected=[r for r in rows if (r['method'],r['source_width'],r['target_width'])==(method,s,t)]
        assert sorted(r['pair'] for r in selected)==[0,1]
        values=[100*r['joint_accuracy'] for r in selected]
        points.append(dict(method=method,source_width=s,target_width=t,source_parameters=counts[s],feature_compression_percent=100*(1-t/(2*s)),mean_joint_accuracy_percent=statistics.mean(values),sample_sd_pp=statistics.stdev(values),pairs='0,1'))
    output.mkdir(parents=True,exist_ok=True)
    (output/'capacity_points.json').write_text(json.dumps(dict(points=points,definition='Feature-width compression = 1 - target width / sum of the two source widths; not parameter compression',source_size='Native learned parameter count per source, excluding expanded inference kernels',evaluation='CIFAR-10, C4, six shared blocks, baseline normalization, four-action validation, matched pairs 0/1',interpolation=False),indent=2)+'\n')
    with (output/'capacity_points.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(10,7));ax=fig.add_subplot(111,projection='3d')
    eq=sorted([p for p in points if p['method']=='regular_full'],key=lambda p:(p['source_width'],p['target_width']))
    norm=Normalize(10,80)
    for p in eq:
        x=p['source_parameters']/1e6;y=p['feature_compression_percent'];z=p['mean_joint_accuracy_percent'];sd=p['sample_sd_pp']
        ax.plot([x,x],[y,y],[z-sd,z+sd],color='#345b65',alpha=.75,lw=1.5)
        ax.scatter(x,y,z,c=[z],cmap='viridis',norm=norm,s=85,edgecolor='white',linewidth=.7,depthshade=False)
    for group in ([p for p in eq if p['source_width']==4],[p for p in eq if p['source_width']==p['target_width']]):
        group=sorted(group,key=lambda p:(p['source_width'],p['feature_compression_percent']))
        ax.plot([p['source_parameters']/1e6 for p in group],[p['feature_compression_percent'] for p in group],[p['mean_joint_accuracy_percent'] for p in group],ls='--',color='#3e7174',lw=1,alpha=.6)
    ax.set(xlabel='Source size (M learned parameters)',ylabel='Feature-width compression (%)',zlabel='Joint accuracy (%)',xticks=[counts[w]/1e6 for w in (1,2,4)],yticks=[50,75,87.5],zlim=(0,85))
    ax.set_xticklabels(['0.088 (×1)','0.348 (×2)','1.390 (×4)'],fontsize=9)
    ax.view_init(elev=23,azim=-58);ax.set_box_aspect((1.3,1,1))
    fig.suptitle('Equivariant merging with fitting: capacity and compression',y=.97)
    fig.text(.5,.03,'Measured means ± sample SD, pairs 0/1. Dashed lines guide the eye; no fitted surface.\nCompression is relative to both concatenated source feature widths. Full sharing; validation only.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.01,right=.92,bottom=.13,top=.91)
    for ext in ('png','pdf'):fig.savefig(output/f'size_compression_joint.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for method in NAMES:
        selected=[p for p in points if p['method']==method]
        if not selected:continue
        for ax,group,key in [(axes[0],[p for p in selected if p['source_width']==p['target_width']],'source_width'),(axes[1],[p for p in selected if p['source_width']==4],'feature_compression_percent')]:
            group=sorted(group,key=lambda p:p[key])
            ax.errorbar([p[key] for p in group],[p['mean_joint_accuracy_percent'] for p in group],yerr=[p['sample_sd_pp'] for p in group],marker='o',capsize=3,lw=1.6,color=COLORS[method],label=NAMES[method])
    axes[0].set(title='Fixed compression: 50%',xlabel='Source width multiplier',ylabel='Joint accuracy (%)',xticks=[1,2,4],ylim=(0,85))
    axes[1].set(title='Fixed sources: ×4',xlabel='Feature-width compression (%)',ylabel='Joint accuracy (%)',xticks=[50,75,87.5],ylim=(0,85))
    for ax in axes:ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    for ext in ('png','pdf'):fig.savefig(output/f'capacity_slices.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--ablation',type=Path);a=p.parse_args();main(a.output,a.ablation)
