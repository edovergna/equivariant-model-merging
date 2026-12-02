"""Two-pair validation-only target-width pilot using frozen CIFAR source moments."""
import argparse
import json
import statistics
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int);p.add_argument('--summary',action='store_true')
    args=p.parse_args();manifest=json.loads((args.root/'manifest.json').read_text())
    campaign=Path(manifest['campaign']);sys.path.insert(0,str(campaign/'merge_code'))
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from experiments import cifar_campaign as c
    from experiments.planar.target_width import two_source_zipit
    from experiments.planar.regular_ward import regular_orbit_ward
    from common.runtime import write_json
    if args.summary:
        rows=[];missing=[]
        for entry in manifest['entries']:
            path=args.root/entry['run']/ 'merges'/f"pair_{entry['pair']}"/'blocks_9'/'results.json'
            if path.exists():rows.extend(dict(r,cohort=entry['group'],width_ratio=entry['ratio']) for r in json.loads(path.read_text()))
            else:missing.append(entry)
        for group in ['C4','D4']:
            for pair in [0,1]:
                path=campaign/group/'merges'/f'pair_{pair}'/'blocks_9'/'results.json'
                rows.extend(dict(r,cohort=group,width_ratio=1.) for r in json.loads(path.read_text()))
        groups=[]
        for group in ['C4','D4']:
            for ratio in [.75,1.,1.25]:
                for method in c.METHODS:
                    local=[r for r in rows if r['cohort']==group and r['width_ratio']==ratio and r['method']==method]
                    if not local:continue
                    row=dict(group=group,width_ratio=ratio,method=method,n=len(local))
                    for metric in ['joint_accuracy','mean_task_accuracy','flops','mean_invariance_error']:
                        values=[r[metric] for r in local];row[metric]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else None)
                    groups.append(row)
        write_json(args.root/'summary.json',dict(groups=groups,rows=rows,missing=missing,test_evaluated=False,exploratory=True))
        print(json.dumps(groups,indent=2));return
    torch.set_num_threads(4);c.seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    entry=manifest['entries'][args.index];group=entry['group'];ratio=entry['ratio'];pair=entry['pair'];order=4 if group=='C4' else 8
    original=campaign/group;root=args.root/entry['run'];config=json.loads((root/'config.json').read_text())
    output=root/'maps'/f'pair_{pair}';output.mkdir(parents=True,exist_ok=True)
    def fit(records, destination=None):
        variants={name:[] for name in c.METHODS};actions=[];targets=[]
        for i,record in enumerate(records):
            n=len(record['sum']);fields=n//(2*order)
            target=order*max(1,int(fields*ratio+.5));targets.append(target)
            path=None if destination is None else destination/f'interface_{i}.pt'
            if path is not None and path.exists(): result=torch.load(path,weights_only=False)
            else:
                corr=c.r.study.similarities(record,group)[0]
                scalar=two_source_zipit(corr,target)
                equal=c.r.canonical_regular_map(regular_orbit_ward(corr,target,group),group)
                fitted=c.r.fit_equivariant_decoder(record,equal,group,1.,1e-4)
                action=c.r.quotient_actions(equal.unmerge,group)
                for mapping in [equal,fitted]:
                    c.r.dense_map_checks(mapping.merge,mapping.unmerge,action,group)
                    c.r.regular_map_audit(mapping,group)
                result=dict(variants=dict(official_scalar=scalar,scalar_fit_full=c.r.fit_scalar_maps([record],[scalar],1e-4,group_name=group)[0],regular_equal=equal,regular_full=fitted),action=action)
                if path is not None:torch.save(result,path)
            for method in c.METHODS:variants[method].append(result['variants'][method])
            actions.append(result['action'])
            print(f'{group} pair={pair} ratio={ratio} interface={i+1}/{len(records)} target={target}',flush=True)
        return dict(variants=variants,actions=actions,targets=targets)
    gate=output/'gate.json'
    if not gate.exists():
        small=json.loads(json.dumps(config));small['architecture']['fields']=[1,2,4]
        native=[c.native(small).cuda().eval() for _ in range(2)]
        sources=[c.r.TensorResidual(m).cuda().eval() for m in native]
        probe=torch.randn(8,3,33,33);cal=DataLoader(TensorDataset(probe,torch.arange(8)%5),batch_size=4)
        records=c.r.collect_backbone_statistics(sources,cal,'cuda',8,32)
        # Verify the two-source adapter reproduces the original half-width matcher.
        corr=c.r.study.similarities(records[0],group)[0]
        a=two_source_zipit(corr,len(corr)//2);ns,_=c.r.official()
        m,u=ns['match_tensors_zipit']({'cossim':corr.clone()},r=.5,a=.3,b=1.)
        torch.testing.assert_close(a.merge,m,atol=0,rtol=0);torch.testing.assert_close(a.unmerge,u,atol=0,rtol=0)
        payload=fit(records);images=probe[:2].cuda()
        for method in c.METHODS:
            model=c.make_model(small,sources,payload['variants'],payload['actions'],method,9).eval()
            c.optimize_shortcuts(model)
            with torch.inference_mode():expected=model(images)
            restored=c.make_model(small,sources,payload['variants'],payload['actions'],method,9)
            c.optimize_shortcuts(restored);restored.load_state_dict(model.state_dict(),strict=True);restored.eval()
            with torch.inference_mode():torch.testing.assert_close(restored(images),expected,atol=0,rtol=0)
            if method.startswith('regular'):
                assert c.hidden(restored,images,group,payload['actions'])['relative_rms']<2e-5
            del model,restored
        write_json(gate,dict(passed=True,group=group,ratio=ratio,nine_block_target_width_reload=True,half_width_scalar_parity=True))
        del native,sources,payload;torch.cuda.empty_cache()
    path=original/'maps'/f'pair_{pair}'/'moments.pt'
    assert c.digest(path)==entry['moments_sha256']
    records=torch.load(path,weights_only=True)
    if not (output/'complete.json').exists():
        payload=fit(records,output);torch.save(payload,output/'maps.pt')
        original_protocol=json.loads((original/'maps'/f'pair_{pair}'/'protocol.json').read_text())
        write_json(output/'protocol.json',dict(entry=entry,target_scalar_widths=payload['targets'],calibration_indices=original_protocol['calibration_indices'],test_evaluated=False,
            source_config_unchanged=True,source_sha256=original_protocol['sources'],rounding='nearest regular field, ties upward'))
        write_json(output/'complete.json',dict(passed=True,test_evaluated=False))
    c.merge(root,config,pair*7)


if __name__=='__main__':main()
