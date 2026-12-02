"""Paired regular mean/copy versus fitted maps, with saved partitions frozen."""
import argparse
import json
import statistics
from pathlib import Path
import torch
from common.runtime import artifact_path, save_checkpoint, seed_everything, write_json, inference_flops
from experiments.planar import residual_merging as r
from experiments.planar import task_study as study
from experiments.planar.orbit_merging import quotient_actions
from merging.planar.zipit import ZipMap, recalibrate_batch_norm
from training.planar.runtime import checkpoint_sha256
from experiments.planar.fit_ablation import map_errors


def run(launch, index):
    torch.set_num_threads(4); seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda')
    entry=json.loads((launch/'study.json').read_text())['entries'][index]
    for path,digest in entry['hashes'].items():
        assert checkpoint_sha256(artifact_path(path))==digest, path
    output=launch/f'run_{index}'; output.mkdir(exist_ok=False)
    native,sources,cal,val,ids,source_records=r.inputs(entry['config'],artifact_path(entry['source']),r.ROOT/'data',device,entry['pair'])
    assert ids==entry['calibration_indices']
    assert [s['sha256'] for s in source_records]==[s['sha256'] for s in entry['sources']]
    maps_path=artifact_path(entry['maps'])
    saved=torch.load(maps_path,weights_only=True,map_location='cpu')
    variants={m:[ZipMap(x['merge'],x['unmerge'],x['metadata']) for x in saved[m]] for m in ('regular_equal','regular_full')}
    actions=[quotient_actions(m.unmerge,'C4') for m in variants['regular_equal']]
    audits={m:[r.regular_map_audit(x) for x in v] for m,v in variants.items()}
    images=next(iter(cal))[0][:8].to(device)
    checks=r.backbone_checks(native,sources,images)
    records=torch.load(artifact_path(entry['moments']),weights_only=True,map_location='cpu')
    write_json(output/'protocol.json',dict(entry=entry,sources=source_records,calibration_indices=ids,partition_frozen=True,matching_repeated=False,maps_refitted=False,source_training=False,test_evaluated=False,shared_blocks=6,normalization='Identical saved regular_equal affine initialization; same 4096-image four-action BN reset rule; fitted checkpoint reused',map_audits=audits,source_checks=checks))
    rows=[]
    for method in ('regular_full','regular_equal'):
        model=r.benchmark_model(sources,variants,method,6,actions).to(device)
        if method=='regular_full':
            model.load_state_dict(torch.load(artifact_path(entry['checkpoint']),weights_only=True,map_location=device)['state_dict'],strict=True)
        else:
            seen=recalibrate_batch_norm(model,cal,device,entry['config']['merging']['recalibration_examples'])
            assert seen==4096
        model.eval()
        save_checkpoint(output/f'{method}.pt',model,dict(method=method,entry=entry))
        restored=r.benchmark_model(sources,variants,method,6,actions).to(device).eval()
        restored.load_state_dict(torch.load(output/f'{method}.pt',weights_only=True,map_location=device)['state_dict'],strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(restored(images),model(images),atol=0,rtol=0)
            hidden=r.backbone_equivariance(restored,images)
        metrics,predictions=study.evaluate(restored,val,device)
        assert hidden['relative_rms']<2e-5 and metrics['mean_invariance_error']<1e-8
        if method=='regular_full':
            before=torch.load(artifact_path(entry['predictions']),weights_only=True,map_location='cpu')
            torch.testing.assert_close(predictions['labels'],before['labels'],atol=0,rtol=0)
            torch.testing.assert_close(predictions['logits'],before['logits'],atol=6e-5,rtol=5e-4)
            for key in ('mean_task_accuracy','joint_accuracy','task_a_accuracy','task_b_accuracy'):
                assert abs(metrics[key]-entry['fitted_metrics'][key])<1e-8,(method,key)
        torch.save(predictions,output/f'{method}_predictions.pt')
        rows.append(dict(method=method,pair=entry['pair'],source_width=entry['source_width'],target_width=entry['target_width'],strict_reload=True,hidden_equivariance=hidden,reconstruction=[map_errors(rec,m) for rec,m in zip(records,variants[method])],**metrics,**study.resources(restored),inference_flops=inference_flops(restored,images[:1])))
        write_json(output/'results.json',rows)
        print(f"{method}: avg={metrics['mean_task_accuracy']:.2%} joint={metrics['joint_accuracy']:.2%}",flush=True)
        del model,restored
    write_json(output/'complete.json',dict(passed=True,rows=2,fitted_predictions_reproduced=True,test_evaluated=False))


def summarize(launch):
    torch.set_num_threads(2)
    entries=json.loads((launch/'study.json').read_text())['entries']
    rows=[]
    for index,entry in enumerate(entries):
        path=launch/f'run_{index}'
        assert json.loads((path/'complete.json').read_text())['passed']
        current=json.loads((path/'results.json').read_text());assert len(current)==2
        for row in current:
            p=torch.load(path/f"{row['method']}_predictions.pt",weights_only=True,map_location='cpu')
            z,y=p['logits'],p['labels']; assert z.shape==(5000,4,10)
            prob=torch.cat([z[:,:,:5].softmax(-1),z[:,:,5:].softmax(-1)],-1)+2
            assert abs((prob.argmax(-1)==y[:,None]).double().mean().item()-row['joint_accuracy'])<1e-10
            for task,key in enumerate(('task_a_accuracy','task_b_accuracy')):
                mask=y//5==task
                acc=(z[mask,:,task*5:(task+1)*5].argmax(-1)==(y[mask]%5)[:,None]).double().mean().item()
                assert abs(acc-row[key])<1e-10
            rows.append(row)
    out=launch/'summary';out.mkdir(exist_ok=False)
    lines=['# Frozen-partition equivariant fitting ablation','','Six shared blocks; four-action validation; no test evaluation. Mean ± sample SD. Fitted reference predictions reproduced.','', '| Source width | Target width | Pairs | Unfitted joint % | Fitted joint % | Paired gain pp |','|---|---|---|---|---|---|']
    groups=[]
    for source,target in sorted({(e['source_width'],e['target_width']) for e in entries}):
        selected=[r for r in rows if r['source_width']==source and r['target_width']==target]
        pairs=sorted({r['pair'] for r in selected})
        for cohort in [pairs]+([[0,1],[2,3,4]] if len(pairs)==5 else []):
            eq=[next(r for r in selected if r['pair']==p and r['method']=='regular_equal') for p in cohort]
            fit=[next(r for r in selected if r['pair']==p and r['method']=='regular_full') for p in cohort]
            a=[100*r['joint_accuracy'] for r in eq];b=[100*r['joint_accuracy'] for r in fit];d=[y-x for x,y in zip(a,b)]
            def fmt(v):return f'{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}'
            lines.append(f'| {source} | {target} | {cohort} | {fmt(a)} | {fmt(b)} | {fmt(d)} |')
            groups.append(dict(source_width=source,target_width=target,pairs=cohort,unfitted_joint=a,fitted_joint=b,paired_gain_pp=d))
    write_json(out/'summary.json',dict(rows=rows,groups=groups,test_evaluated=False))
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'complete.json',dict(passed=True,rows=len(rows),prediction_accuracies_verified=True,test_evaluated=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--summary',action='store_true');a=p.parse_args()
    if a.summary:summarize(a.launch)
    else:run(a.launch,a.index)
