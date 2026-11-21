"""Audit and plot saved C4 fitted maps; no fitting or inference."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--maps',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(2)
saved=torch.load(a.maps,map_location='cpu',weights_only=True)
rows=[]
for index,record in enumerate(saved['regular_full']):
    row={'interface':index}
    for name in ('merge','unmerge'):
        m=record[name].double()
        blocks=m.reshape(m.shape[0]//4,4,m.shape[1]//4,4).permute(0,2,1,3)
        expected=torch.stack([blocks[:,:,0].roll(g,-1) for g in range(4)],dim=2)
        row[name]={'shape':list(m.shape),'max_block_shift_error':float((blocks-expected).abs().max()),
            'relative_block_shift_error':float((blocks-expected).norm()/m.norm())}
        assert row[name]['max_block_shift_error']<2e-6
    rows.append(row)
m=saved['regular_full'][0]['merge'].double()
u0=saved['regular_equal'][0]['unmerge'].double()
m0=(u0/u0.sum(0)).T
blocks=m.reshape(m.shape[0]//4,4,m.shape[1]//4,4).permute(0,2,1,3)
# Show a block with the strongest non-single-shift contribution.
score=blocks[:,:,0].square().sum(-1)-blocks[:,:,0].square().amax(-1)
flat=int(score.argmax()); i,j=divmod(flat,blocks.shape[1]); block=blocks[i,j]
fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
limit=float(torch.maximum(m.abs().max(),m0.abs().max()))
for ax,v,title in zip(axes[:2],[m0,m],['Cluster-mean anchor M0','Saved fitted encoder M']):
    im=ax.imshow(v.numpy(),cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_title(title);ax.set_xlabel('Concatenated source coordinates');ax.set_ylabel('Target coordinates')
fig.colorbar(im,ax=list(axes[:2]),shrink=.8)
axes[2].imshow(block.numpy(),cmap='RdBu_r',vmin=-float(block.abs().max()),vmax=float(block.abs().max()))
for r in range(4):
    for c in range(4): axes[2].text(c,r,f'{block[r,c]:.5f}',ha='center',va='center',fontsize=9)
axes[2].set_title(f'Actual 4 x 4 block: target {i}, source {j}')
axes[2].set_xticks(range(4));axes[2].set_yticks(range(4))
for ext in ('png','pdf'):fig.savefig(a.output/f'map_structure.{ext}',dpi=180)
report=dict(source=str(a.maps),source_sha256=hashlib.sha256(a.maps.read_bytes()).hexdigest(),
    selection='interface 0; block maximizing squared first-row norm minus largest squared coefficient',
    block_indices=[i,j],block=block.tolist(),audits=rows)
(a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
