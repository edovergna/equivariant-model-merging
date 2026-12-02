"""Fixed x4 sources, full sharing, variable target width. No training."""
import argparse
import ast
import copy
import inspect
import json
from pathlib import Path
import torch
from torch.utils.data import Subset
from common.runtime import artifact_path, inference_flops, save_checkpoint, seed_everything, write_json
from common.zipit_reference import official
from experiments.planar import residual_merging as r
from experiments.planar import task_study as study
from experiments.planar.fit_ablation import heldout_indices, map_errors
from experiments.planar.orbit_merging import orbit_ward, scalar_ward, fit_equivariant_decoder, quotient_actions
from merging.planar.zipit import ZipMap, recalibrate_batch_norm
from training.planar.runtime import make_loader, checkpoint_sha256


def two_source_zipit(correlation,target):
    """Pinned algorithm, with source count decoupled from retained fraction."""
    ns,provenance=official()
    tree=ast.parse((r.ROOT/'.deps/ZipIt/matching_functions.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='match_tensors_zipit')
    count=0
    for node in ast.walk(fn):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='num_models' for t in node.targets):
            node.value=ast.Constant(2);count+=1
    assert count==1
    scope=dict(ns);exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'two_source_zipit','exec'),scope)
    m,u=scope['match_tensors_zipit']({'cossim':correlation.clone()},r=1-target/len(correlation),a=.3,b=1.)
    assert m.shape==(target,len(correlation))
    return ZipMap(m,u,dict(matcher='pinned ZipIt with explicit two sources',upstream=provenance,target=target))


def maps_for(records,scale):
    variants={k:[] for k in ('official_scalar','scalar_fit_full','ward_equal','ward_fit_full','regular_equal','regular_full')}
    for record in records:
        corr=study.similarities(record)[0];target=len(corr)*scale//8
        variants['official_scalar'].append(two_source_zipit(corr,target))
        variants['ward_equal'].append(scalar_ward(corr,target))
        anchor=r.canonical_regular_map(orbit_ward(corr,target,regular_only=True))
        variants['regular_equal'].append(anchor)
        variants['regular_full'].append(fit_equivariant_decoder(record,anchor,'C4',1.,1e-4))
    for fitted,anchor in [('scalar_fit_full','official_scalar'),('ward_fit_full','ward_equal')]:
        variants[fitted]=r.fit_scalar_maps(records,variants[anchor],ridge=1e-4,partition_name=anchor)
    return variants


def run(launch,pair,scale,check):
    torch.set_num_threads(4);seed_everything(0)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((launch/'study.json').read_text())
    entry=manifest['entries'][pair]
    config=entry['config'];ref=artifact_path(entry['reference'])
    output=launch/('gate' if check else f'pair_{pair}_target{scale}')
    output.mkdir(parents=True,exist_ok=False)
    for path,digest in manifest['frozen_files'].items():assert checkpoint_sha256(artifact_path(path))==digest,path
    native,sources,cal,val,ids,source_records=r.inputs(config,artifact_path(entry['source']),r.ROOT/'data',device,pair)
    previous=json.loads((ref/'protocol.json').read_text())
    assert ids==previous['calibration_indices']
    for old,new in zip(previous['sources'],source_records):
        assert old['sha256']==new['sha256'] if 'sha256' in old else checkpoint_sha256(artifact_path(old['checkpoint']))==checkpoint_sha256(artifact_path(new['checkpoint']))
    records=torch.load(ref/'block6/activation_statistics.pt',weights_only=True,map_location='cpu')
    images=next(iter(cal))[0][:8].cuda()
    checks=r.backbone_checks(native,sources,images)
    if check:
        # Exact half-width parity on every real saved statistic, without repeating Ward matching.
        ns,_=official()
        for record in records:
            corr=study.similarities(record)[0]
            actual=two_source_zipit(corr,len(corr)//2)
            m,u=ns['match_tensors_zipit']({'cossim':corr.clone()},r=.5,a=.3,b=1.)
            torch.testing.assert_close(actual.merge,m,atol=0,rtol=0);torch.testing.assert_close(actual.unmerge,u,atol=0,rtol=0)
        # Real target-shaped legal maps test narrow network construction/reload/symmetry.
        for width in (1,2):
            anchors=[]
            for record in records:
                n=len(record['sum']);k=n*width//8
                u=torch.zeros(n,k);u[torch.arange(n),torch.arange(n)%k]=1
                anchors.append(ZipMap((u/u.sum(0)).T,u,{}))
            fitted=[fit_equivariant_decoder(rec,a,'C4',1.,1e-4) for rec,a in zip(records,anchors)]
            actions=[quotient_actions(a.unmerge,'C4') for a in anchors]
            model=r.ResidualBackboneMerge(sources,fitted,actions,anchors).cuda().eval()
            with torch.no_grad():
                assert torch.isfinite(model(images)).all()
                hidden=r.hidden_equivariance(model,images)
                assert hidden['relative_rms']<2e-5
            torch.save(model.state_dict(),output/f'target{width}.pt')
            restored=r.ResidualBackboneMerge(sources,fitted,actions,anchors).cuda().eval()
            restored.load_state_dict(torch.load(output/f'target{width}.pt',weights_only=True),strict=True)
            with torch.no_grad():torch.testing.assert_close(restored(images),model(images),atol=0,rtol=0)
        # Small actual matcher fixture checks both narrower ratios before the expensive jobs.
        x=torch.randn(96,32);corr=torch.corrcoef(x.T)
        fake=dict(sum=x.double().sum(0),product=x.double().T@x.double(),count=len(x))
        for width in (1,2):
            variants=maps_for([fake],width)
            for method,sequence in variants.items():assert sequence[0].merge.shape==(4*width,32)
        write_json(output/'complete.json',dict(passed=True,half_width_parity=True,narrow_transport_reload=True,source_checks=checks))
        return
    assert json.loads((launch/'gate/complete.json').read_text())['passed']
    split=json.loads((artifact_path(entry['source'])/'split_indices.json').read_text())
    hold=heldout_indices(split,cal.dataset.dataset.targets,ids)
    loader=make_loader(Subset(cal.dataset.dataset,hold),config['training'],device,20261110)
    held=r.collect_backbone_statistics(sources,loader,device,1024,config['merging']['samples_per_batch'])
    variants=maps_for(records,scale)
    actions=[quotient_actions(a.unmerge,'C4') for a in variants['regular_equal']]
    for m in variants['regular_full']:r.regular_map_audit(m)
    torch.save({k:[dict(merge=m.merge,unmerge=m.unmerge,metadata=m.metadata) for m in v] for k,v in variants.items()},output/'maps.pt')
    torch.save(held,output/'heldout_moments.pt')
    write_json(output/'protocol.json',dict(entry=entry,sources=source_records,target_scale=scale,fit_indices=ids[:1024],bn_indices=ids,heldout_indices=hold,shared_blocks=6,relative_ridge=1e-4,source_training=False,test_evaluated=False,matcher_adaptation='explicit two-source count; upstream parity at half width gated',normalization='baseline; original anchor affine and four-view BN reset'))
    rows=[]
    for method in r.MATCHED_METHODS:
        model=r.benchmark_model(sources,variants,method,6,actions).cuda()
        with torch.no_grad():recalibrate_batch_norm(model,cal,device,4096)
        model.eval();save_checkpoint(output/f'{method}.pt',model,dict(method=method,target_scale=scale))
        restored=r.benchmark_model(sources,variants,method,6,actions).cuda().eval()
        restored.load_state_dict(torch.load(output/f'{method}.pt',weights_only=True)['state_dict'],strict=True)
        with torch.no_grad():
            torch.testing.assert_close(restored(images),model(images),atol=0,rtol=0)
            hidden=r.hidden_equivariance(restored,images)
        metrics,predictions=study.evaluate(restored,val,device)
        if method=='regular_full':assert hidden['relative_rms']<2e-5 and metrics['mean_invariance_error']<1e-8
        torch.save(predictions,output/f'{method}_predictions.pt')
        rows.append(dict(method=method,pair=pair,target_scale=scale,shared_blocks=6,**metrics,inference_flops=inference_flops(restored,images[:1]),strict_reload=True,hidden_equivariance=hidden,reconstruction=[dict(fit=map_errors(rec,m),heldout=map_errors(h,m)) for rec,h,m in zip(records,held,variants[method])]))
        write_json(output/'results.json',rows)
    write_json(output/'complete.json',dict(passed=True,rows=4,test_evaluated=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',type=Path,required=True);p.add_argument('--pair',type=int,default=0);p.add_argument('--scale',type=int,choices=[1,2],default=1);p.add_argument('--check',action='store_true')
    a=p.parse_args();run(a.launch,a.pair,a.scale,a.check)
