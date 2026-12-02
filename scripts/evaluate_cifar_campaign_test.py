"""Evaluate frozen validation-selected checkpoints on CIFAR-10 test data only."""
import argparse
import json
import statistics
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pair',type=int);p.add_argument('--summary',action='store_true');p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(args.campaign/'merge_code'))
    import torch
    from experiments import cifar_campaign as c
    from experiments.planar.data import image_dataset
    from common.runtime import write_json,inference_flops
    if args.prepare:
        request=json.loads((args.output/'request.json').read_text())
        root=args.campaign/request['cohort']
        assert c.digest(root/'config.json')==request['config_sha256']
        if (args.output/'protocol.json').exists():
            raise FileExistsError('Test protocol already frozen')
        rows=[];sources={}
        for pair in range(5):
            sources[pair]=json.loads((root/'maps'/f'pair_{pair}'/'source_results.json').read_text())
            for depth in range(3,10):
                directory=root/'merges'/f'pair_{pair}'/f'blocks_{depth}'
                assert json.loads((directory/'complete.json').read_text())['passed']
                local=json.loads((directory/'results.json').read_text())
                assert all(not r['test_evaluated'] for r in local)
                rows.extend(local)
        candidates=[]
        for depth in range(3,9):
            local=[r for r in rows if r['method']=='regular_full' and r['shared_blocks']==depth]
            assert len(local)==5 and {r['pair'] for r in local}==set(range(5))
            if all(r['flops']<=.75*sources[r['pair']]['flops'] for r in local):
                candidates.append((statistics.mean(r['joint_accuracy'] for r in local),depth))
        conditions=[['ensemble',0]]+[[m,9] for m in request['full_methods']]
        if candidates: conditions.append(['regular_full',max(candidates)[1]])
        protocol=dict(request,conditions=conditions,source_sha256={},maps_sha256={},checkpoint_sha256={},
                      partial_candidates=candidates,selection_completed_before_test_access=True)
        for pair in range(5):
            protocol['source_sha256'][str(pair)]={t:c.digest(root/'sources'/f'pair_{pair}'/t/'best.pt') for t in ('a','b')}
            protocol['maps_sha256'][str(pair)]=c.digest(root/'maps'/f'pair_{pair}'/'maps.pt')
            for method,depth in conditions[1:]:
                protocol['checkpoint_sha256'][f'{pair}/{method}/{depth}']=c.digest(root/'merges'/f'pair_{pair}'/f'blocks_{depth}'/f'{method}.pt')
        write_json(args.output/'protocol.json',protocol)
        print('Frozen test conditions:',conditions);return
    protocol=json.loads((args.output/'protocol.json').read_text())
    group=protocol['cohort'];assert group in ('C4','D4')
    order=4 if group=='C4' else 8
    root=args.campaign/group;config=json.loads((root/'config.json').read_text())
    assert c.digest(root/'config.json')==protocol['config_sha256']
    if args.summary:
        rows=[]
        for pair in range(5):
            directory=args.output/f'pair_{pair}'
            assert json.loads((directory/'complete.json').read_text())['passed']
            rows.extend(json.loads((directory/'results.json').read_text()))
        groups=[]
        for method,depth in protocol['conditions']:
            local=[v for v in rows if v['method']==method and v['shared_blocks']==depth]
            assert len(local)==5 and {r['pair'] for r in local}==set(range(5))
            result=dict(method=method,shared_blocks=depth,n=5)
            for key in ('joint_accuracy','mean_task_accuracy','task_a_accuracy','task_b_accuracy','mean_invariance_error','flops','hidden_error'):
                values=[r[key] for r in local]
                result[key]=dict(mean=statistics.mean(values),std=statistics.stdev(values))
            groups.append(result)
        write_json(args.output/'summary.json',dict(groups=groups,rows=rows,test_evaluated=True,protocol=protocol))
        lines=['| Method | Blocks | GFLOPs | Joint (%) | Avg (%) | A (%) | B (%) | Output inv. | Hidden equiv. |',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for g in groups:
            values=[g['method'],str(g['shared_blocks']),f"{g['flops']['mean']/1e9:.2f}"]
            for key in ('joint_accuracy','mean_task_accuracy','task_a_accuracy','task_b_accuracy'):
                values.append(f"{100*g[key]['mean']:.2f} ± {100*g[key]['std']:.2f}")
            for key in ('mean_invariance_error','hidden_error'):
                values.append(f"{g[key]['mean']:.2e} ± {g[key]['std']:.2e}")
            lines.append('| '+' | '.join(values)+' |')
        (args.output/'results.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines));return
    torch.set_num_threads(4);c.seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pair=args.pair;assert pair in range(5)
    output=args.output/f'pair_{pair}';output.mkdir(exist_ok=True)
    if (output/'complete.json').exists():return
    originals,sources,hashes=c.load_sources(root,config,pair)
    assert hashes==protocol['source_sha256'][str(pair)]
    maps_path=root/'maps'/f'pair_{pair}'/'maps.pt'
    assert c.digest(maps_path)==protocol['maps_sha256'][str(pair)]
    payload=torch.load(maps_path,weights_only=False,map_location='cpu')
    data=image_dataset(Path('data'),False,False,'cifar10',augment=False)
    assert len(data)==10000 and torch.bincount(data.targets).tolist()==[1000]*10
    test=c.loader(data,config);images=next(iter(test))[0][:16].cuda()
    rows=[]
    for method,depth in protocol['conditions']:
        destination=output/f'{method}_{depth}'
        metrics_path=destination.with_suffix('.json')
        if metrics_path.exists():rows.append(json.loads(metrics_path.read_text()));continue
        structured=method.startswith('regular')
        if method=='ensemble':
            model=c.r.study.SourcePair(sources).cuda().eval()
            diagnostics=[c.hidden(s,images,group,[c.r.regular_actions(s.blocks[i].conv2.out_channels,group) for i in (2,5,8)]) for s in sources]
            hidden_error=max(d['relative_rms'] for d in diagnostics)
            checkpoint_hash=None
        else:
            path=root/'merges'/f'pair_{pair}'/f'blocks_{depth}'/f'{method}.pt'
            checkpoint_hash=c.digest(path)
            assert checkpoint_hash==protocol['checkpoint_sha256'][f'{pair}/{method}/{depth}']
            model=c.make_model(config,sources,payload['variants'],payload['actions'],method,depth)
            c.optimize_shortcuts(model)
            saved=torch.load(path,map_location='cpu',weights_only=True)
            assert saved['config']==config and saved['method']==method and saved['shared_blocks']==depth
            model.load_state_dict(saved['state_dict'],strict=True);model.eval()
            diagnostics=c.hidden(model,images,group,payload['actions'] if structured else None)
            hidden_error=diagnostics['relative_rms']
        # No fitting, recalibration, optimizer, or checkpoint selection occurs here.
        with torch.inference_mode():metrics,predictions=c.evaluate(model,test,group)
        assert predictions['logits'].shape==(10000,order,10)
        if structured or method=='ensemble':
            assert hidden_error<2e-5 and metrics['mean_invariance_error']<1e-8
        torch.save(predictions,destination.with_suffix('.pt'))
        row=dict(**metrics,method=method,shared_blocks=depth,pair=pair,test_evaluated=True,
                 hidden_error=hidden_error,hidden_equivariance=diagnostics,
                 hidden_probe=f'first 16 test images, all {group} actions',
                 flops=inference_flops(model,images[:1])['total'],checkpoint_sha256=checkpoint_hash,
                 source_sha256=hashes,examples=10000,strict_reload=method!='ensemble')
        write_json(metrics_path,row);rows.append(row)
        print(f'pair={pair} {method} depth={depth} test_joint={100*row["joint_accuracy"]:.2f}',flush=True)
        del model
    write_json(output/'results.json',rows)
    write_json(output/'complete.json',dict(passed=True,conditions=len(rows),test_evaluated=True))


if __name__=='__main__':main()
