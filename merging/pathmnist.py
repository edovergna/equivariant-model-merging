"""PathMNIST standing baselines from frozen 4+5 specialist checkpoints."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import Subset

from common.evaluation_baselines import (
    FULL_SHARING_ONLY, STANDING_PROTOCOL, STRUCTURED, OperatorProjection, complete_rows, depth_exclusion, preflight,
)
from common.reconstruction import reconstruction_error
from common.runtime import environment_info, inference_flops, inference_latency, seed_everything, write_json
from experiments import cifar_campaign as campaign, pathmnist as pathdata
from merging.methods import selected_methods
from experiments.cifar_standing import METHODS, ARCHIVED, average_maps, hidden, projected
from experiments.planar import residual_merging as r
from experiments.planar.finite_group import planar_group
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import recalibrate_batch_norm

PARENTS = {'zipit_project': 'zipit', 'zipit_fit_project': 'zipit_fit'}
MATCH = dict(alpha=.3, beta=1., relative_ridge=1e-4)
SEED = 271828


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def load_sources(root, group, protocol):
    sources, hashes, selected = {}, {}, {}
    config = protocol['config']
    for task in ('a', 'b'):
        directory = root/group/'sources'/'pair_0'/task
        path = directory/'best.pt'
        gate = pathdata.read(directory/'complete.json')
        sha = pathdata.digest(path)
        if not gate['passed'] or sha != gate['checkpoint_sha256']:
            raise ValueError(f'Source {group}/{task} failed its completion or hash check')
        saved = torch.load(path, weights_only=True, map_location='cpu')
        classes = protocol['class_partition'][task]
        if (saved['config'] != config or saved['class_ids'] != classes or saved['group'] != group
                or saved['task'] != task or saved['protocol_sha256'] != pathdata.digest(root/'protocol.json')):
            raise ValueError(f'Source {group}/{task} differs from its protocol')
        native = pathdata.native(config, group, classes).cuda().train()
        native.load_state_dict(saved['state_dict'], strict=True)
        sources[task] = r.TensorResidual(native.eval()).cuda().eval()
        hashes[task], selected[task] = sha, gate['validation']
    return sources, hashes, selected


def task_accuracy(logits, labels, classes):
    ids = torch.tensor(classes)
    mask = torch.isin(labels, ids)
    local = logits[mask].argmax(-1)
    return ids[local] == labels[mask].reshape((-1,) + (1,) * (local.ndim - 1))


@torch.inference_mode()
def measure(model, val, probe, probe_labels, partition, supported, group, spatial):
    model.eval()
    logits, labels = [], []
    for x, y in val:
        logits.append(model(x.cuda()).cpu())
        labels.append(y)
    z, y = torch.cat(logits), torch.cat(labels)
    rotation = torch.stack([model(action(probe)).cpu() for action in spatial], 1)
    sizes = [len(partition[t]) for t in supported]
    results = {}
    for task, own, views in zip(supported, z.split(sizes, -1), rotation.split(sizes, -1)):
        correct = task_accuracy(own, y, partition[task])
        by_view = task_accuracy(views, probe_labels, partition[task])
        probabilities = views.softmax(-1)
        results[task] = dict(accuracy=float(correct.double().mean()), examples=len(correct),
            by_rotation=by_view.double().mean(0).tolist(),
            robust_probe_accuracy=float(by_view.all(1).double().mean()),
            probe_probability_mse=float((probabilities-probabilities[:, :1]).square().sum(-1).mean()),
            probe_logit_max_abs=float((views-views[:, :1]).abs().max()))
    image = probe[:1]
    flops = inference_flops(model, image)['total']
    latency = inference_latency(model, image, warmup=5, iterations=10, rounds=3)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial_memory = torch.cuda.memory_allocated()
    model(image)
    torch.cuda.synchronize()
    return dict(task_aware=results, mean_task_accuracy=sum(v['accuracy'] for v in results.values())/len(results),
                hidden_equivariance=hidden(model, probe[:16], group, spatial),
                resources=dict(flops=flops, flop_convention='two per MAC, dense convolution and matmul',
                    parameters=sum(p.numel() for p in model.parameters()),
                    state_bytes=sum(p.numel()*p.element_size() for p in model.state_dict().values()),
                    latency=latency, forward_peak_allocated_increment=torch.cuda.max_memory_allocated()-initial_memory)), {
                    'logits':z, 'labels':y, 'probe_logits':rotation, 'probe_labels':probe_labels,
                    'supported':list(supported)}


def run(args):
    preflight(METHODS)
    methods = selected_methods(getattr(args, 'methods', None))
    selected_depth = getattr(args, 'depth', None)
    depths = (3, 9) if selected_depth is None else (selected_depth,)
    source_protocol = pathdata.read(args.source/'protocol.json')
    if pathdata.digest(args.archive) != source_protocol['archive_sha256']:
        raise ValueError('Archive differs from training')
    config = source_protocol['config']
    partition = source_protocol['class_partition']
    group = planar_group(args.group)
    transformations = symmetry_actions(group.name)
    spatial = tuple(fn for _,fn in transformations)
    projector = OperatorProjection(group, spatial)
    output = args.output/group.name
    output.mkdir(parents=True, exist_ok=True)
    sources, hashes, selected = load_sources(args.source, group.name, source_protocol)
    with np.load(args.archive, allow_pickle=False) as archive:
        train = pathdata.Specialist(*pathdata.official_split(archive,'train'), list(range(9)),
                                    source_protocol['normalization'])
        valid = pathdata.Specialist(*pathdata.official_split(archive,'val'), list(range(9)),
                                    source_protocol['normalization'])
    # Balance the source tasks and use the exact same rows for the two groups.
    rng = np.random.default_rng(SEED)
    by_task = [rng.permutation(np.flatnonzero(np.isin(train.labels,partition[t])))[:2048] for t in ('a','b')]
    norm_ids = np.stack(by_task, axis=1).flatten().tolist()
    probe_ids = rng.permutation(len(valid))[:128].tolist()
    cal = pathdata.batches(Subset(train,norm_ids[:1024]),config['training'])
    norm = pathdata.batches(Subset(train,norm_ids),config['training'])
    val = pathdata.batches(valid,config['training'])
    probe_rows = [valid[i] for i in probe_ids]
    probe = torch.stack([x for x,_ in probe_rows]).cuda()
    probe_labels = torch.tensor([y for _,y in probe_rows])
    protocol = dict(protocol=STANDING_PROTOCOL, methods=list(methods), group=group.name, depths=list(depths),
        split='validation', test_evaluated=False, width_ratio=1., seeds=config['seeds'], source_sha256=hashes,
        class_partition=partition, source_validation=selected, archive_sha256=source_protocol['archive_sha256'],
        training_protocol_sha256=pathdata.digest(args.source/'protocol.json'),
        calibration_rows=norm_ids[:1024], normalization_rows=norm_ids, probe_validation_rows=probe_ids,
        normalization='training only, identity views, common cumulative BN; regular fields orbit tied',
        calibration='paired identity views and 512 spatial locations per batch; group symmetrization for fitting',
        scoring='known task, macro average of the two identity-view specialist accuracies',
        action_order=[name for name,_ in transformations], settings=MATCH, accelerator=torch.cuda.get_device_name(),
        environment=environment_info(torch.device('cuda')), precision='FP32, TF32 disabled')
    path = output/'protocol.json'
    if path.exists() and pathdata.read(path) != json.loads(json.dumps(protocol)):
        raise ValueError('Evaluation protocol differs from previous output')
    write_json(path,protocol)
    map_path, moment_path = output/'maps.pt',output/'moments.pt'
    if not map_path.exists():
        start = time.perf_counter()
        records = r.collect_backbone_statistics(list(sources.values()),cal,'cuda',1024,rotations=False)
        variants, actions = campaign.campaign_maps(records,MATCH,group.name)
        variants['weight_avg'] = average_maps(records,group,False)
        variants['equiv_align_avg'] = average_maps(records,group,True)
        diagnostics = {}
        for name, mappings in variants.items():
            diagnostics[name] = []
            for mapping, record in zip(mappings,records):
                m,u = mapping.merge.double(), mapping.unmerge.double()
                error = reconstruction_error(record['product']/record['count'],m,u)
                audit = r.regular_map_audit(mapping,group.name) if name in (
                    'weight_avg','equiv_align_avg','regular_equal','regular_full') else {}
                diagnostics[name].append(dict(mapping.metadata, **audit, raw_error=error, target_channels=len(m),
                                               samples=record['count']))
        save(moment_path,records)
        write_json(output/'map_diagnostics.json',dict(rows=diagnostics,preparation_seconds=time.perf_counter()-start))
        save(map_path,dict(variants={k:[dict(merge=m.merge,unmerge=m.unmerge,metadata=m.metadata) for m in v]
                                     for k,v in variants.items()},actions=actions))
    saved = torch.load(map_path,weights_only=True,map_location='cpu')
    variants = {k:[r.ZipMap(**m) for m in maps] for k,maps in saved['variants'].items()}
    actions = saved['actions']
    maps_hash = pathdata.digest(map_path)
    for depth in depths:
        directory = output/f'blocks_{depth}'
        directory.mkdir(exist_ok=True)
        rows = []

        def build(method):
            if method in PARENTS:
                parent = PARENTS[method]
                predecessor = pathdata.read(directory/f'{parent}.json')
                source_model, _ = build(parent)
                path = directory/f'{parent}.pt'
                sha = pathdata.digest(path)
                if sha != predecessor['checkpoint_sha256']:
                    raise ValueError('Exact projection predecessor differs')
                source_model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state_dict'],
                                             strict=True)
                return projected(source_model,projector), dict(method=parent,checkpoint_sha256=sha)
            key = ARCHIVED.get(method,method)
            if method in FULL_SHARING_ONLY:
                model = r.ResidualBackboneMerge(list(sources.values()), variants[key], actions=actions).cuda()
            else:
                model = campaign.make_model(dict(cohort=group.name),list(sources.values()),variants,actions,key,depth)
            campaign.optimize_shortcuts(model)
            return model,None

        for method in methods:
            path = directory/f'{method}.json'
            metadata = dict(method=method, group=group.name, shared_blocks=depth, split='validation',
                            source_sha256=hashes, maps_sha256=maps_hash, test_evaluated=False)
            if reason := depth_exclusion(method, depth, len(sources['a'].blocks)):
                row = dict(**metadata, status='not_applicable', reason=reason)
                write_json(path,row)
                rows.append(row)
                continue
            if path.exists() and pathdata.read(path)['status']=='complete':
                rows.append(pathdata.read(path))
                continue
            start = time.perf_counter()
            try:
                supported = ('a','b')
                if method in ('source_a','source_b'):
                    supported = (method[-1],)
                    model = sources[method[-1]]
                elif method=='ensemble':
                    model = r.study.SourcePair(list(sources.values()))
                else:
                    model, predecessor = build(method)
                    with torch.no_grad():
                        recalibrate_batch_norm(model,norm,'cuda',4096,input_actions=[lambda x:x])
                    model.eval()
                    file = directory/f'{method}.pt'
                    campaign.checkpoint(file,model,config,**metadata,predecessor=predecessor)
                    restored,_ = build(method)
                    restored.load_state_dict(torch.load(file,weights_only=True,map_location='cpu')['state_dict'],
                                             strict=True)
                    with torch.inference_mode():
                        torch.testing.assert_close(restored.eval()(probe[:2]),model(probe[:2]),rtol=0,atol=0)
                    del restored
                    metadata.update(checkpoint_sha256=pathdata.digest(file),predecessor=predecessor,strict_reload=True)
                torch.cuda.synchronize()
                setup = time.perf_counter()-start
                metrics,predictions = measure(model,val,probe,probe_labels,partition,supported,group,spatial)
                file = directory/f'{method}_predictions.pt'
                save(file,predictions)
                row = dict(**metadata,**metrics,setup_seconds=setup,prediction_sha256=pathdata.digest(file),
                           status='complete')
                if method in STRUCTURED and (metrics['hidden_equivariance']['max_relative_rms']>=2e-5
                        or any(v['probe_probability_mse']>=1e-8 for v in metrics['task_aware'].values())):
                    row.update(status='failed', reason='FP32 hidden or output equivariance exceeded tolerance')
            except Exception as error:
                row = dict(**metadata,status='failed',reason=f'{type(error).__name__}: {error}')
            write_json(path,row)
            rows.append(row)
            print(group.name,depth,method,row.get('mean_task_accuracy'),row.get('reason',''),flush=True)
        passed = complete_rows(rows, methods)
        write_json(directory/'results.json',rows)
        write_json(directory/'complete.json',dict(passed=passed,rows=len(rows),test_evaluated=False))
    if not all(pathdata.read(output/f'blocks_{depth}'/'complete.json')['passed'] for depth in depths):
        raise RuntimeError('One or more standing rows failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--archive',type=Path,default=Path('data/pathmnist/pathmnist.npz'))
    parser.add_argument('--group',choices=('C4','D4'),required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    run(args)
