"""Prepare official ModelNet meshes and train one disjoint specialist pair."""
import argparse
import json
from pathlib import Path
import shutil
import time

import torch

from training.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import save_checkpoint, seed_everything, select_device, write_json
from training.volumetric.cube import ROTATIONS, act, rotate, rotation_group
from common.checksums import digest
from training.volumetric.model import CubeResNet
from training.volumetric.runtime import loader, runtime
from training.planar.disjoint_tasks import evaluate_task
from training.modelnet40.data import MODELNET_DATASETS, Voxels, cache_voxels, index_archive, plan_splits

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def prepare(args, config):
    root = args.out
    dataset = config.get('dataset', 'ModelNet40')
    _, _, url = MODELNET_DATASETS[dataset]
    root.mkdir(parents=True, exist_ok=True)
    group, rotations = rotation_group(config['model'].get('group_name', 'O'))
    reused = getattr(args, 'reuse_voxels', None)
    if reused:
        previous = read(reused/'protocol.json')
        previous_ready = read(reused/'ready.json')
        if digest(reused/'protocol.json') != previous_ready['protocol_sha256']:
            raise ValueError('Reference voxel protocol changed')
        if any(config[key] != previous['config'][key] for key in ('split', 'voxelization')):
            raise ValueError('Cannot reuse voxel inputs under different preprocessing')
        if digest(args.archive) != previous['archive_sha256']:
            raise ValueError('Reference voxel archive differs')
        classes, members, tasks = (previous[k] for k in ('labels', 'members', 'task_ids'))
        split_sizes = previous['split_sizes']
    else:
        split = index_archive(args.archive, dataset)
        classes, members, tasks = plan_splits(split['train'], dataset=dataset, **config['split'])
        split_sizes = {name:len(rows) for name,rows in split.items()}
    files = sorted((*ROOT.glob('training/modelnet40/*.py'),
                    ROOT/'training/volumetric/cube.py', ROOT/'training/volumetric/model.py',
                    ROOT/'common/checksums.py', ROOT/'training/volumetric/runtime.py',
                    ROOT/'training/planar/disjoint_tasks.py', ROOT/'common/finite_group.py',
                    ROOT/'training/engine.py', ROOT/'common/runtime.py', ROOT/'jobs/train_specialists.sh'))
    code = {str(f.relative_to(ROOT)):digest(f) for f in files}
    counts = {name:[sum(label in task for _,label in records) for task in tasks]
              for name,records in members.items()}
    manifest = dict(config=config, source_url=url, archive_sha256=digest(args.archive),
                    split_sizes=split_sizes, labels=classes,
                    members=members, task_ids=tasks, task_counts=counts, code_sha256=code,
                    group=('24 proper cube rotations' if group.name == 'O' else group.name),
                    group_ordering=ROTATIONS[list(rotations)].tolist(),
                    test_evaluated=False, validation_selection='minimum own-task validation cross entropy',
                    voxelization='AABB-centered isotropic scale; seeded stratified surface samples and trilinear density')
    if reused:
        manifest['voxel_reference_protocol_sha256'] = previous_ready['protocol_sha256']
    path = root/'protocol.json'
    if path.exists():
        if read(path) != json.loads(json.dumps(manifest)):
            raise ValueError('Run directory belongs to a different archive, config or source snapshot')
    else:
        for relative in code:
            dst = root/'code'/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/relative,dst)
        write_json(path,manifest)
    print(f'Official splits: {manifest["split_sizes"]}; specialist counts: {counts}',flush=True)
    hashes = {}
    for name,records in members.items():
        path = root/f'{name}.npy'
        if reused:
            reference = (reused/f'{name}.npy').resolve()
            if digest(reference) != previous_ready['voxel_sha256'][name]:
                raise ValueError(f'Cannot reuse changed {name} cache')
            if not path.is_symlink() and not path.exists():
                path.symlink_to(reference)
            if path.resolve() != reference:
                raise ValueError(f'Existing {name} cache points to a different file')
            hashes[name] = previous_ready['voxel_sha256'][name]
        else:
            cache_voxels(args.archive,records,path,**config['voxelization'],workers=args.prepare_workers)
            hashes[name] = digest(path)
    write_json(root/'ready.json',dict(voxel_sha256=hashes,protocol_sha256=digest(root/'protocol.json')))
    print('Development voxel caches ready',flush=True)


@torch.inference_mode()
def symmetry_gate(model, images):
    model.eval()
    export = model.export()
    reference = {}
    logits = model(images,reference)
    max_hidden, max_logit = 0., 0.
    _, rotations = rotation_group(model.group_name)
    for g, rotation in enumerate(rotations):
        trace = {}
        transformed = rotate(images,rotation)
        actual = model(transformed,trace)
        torch.testing.assert_close(export(transformed),actual,atol=2e-6,rtol=2e-5)
        max_logit = max(max_logit,float((actual-logits).abs().max()))
        for key,value in reference.items():
            wanted = act(value,g,model.group_name)
            error = (trace[key]-wanted).norm()/wanted.norm().clamp_min(1e-12)
            max_hidden = max(max_hidden,float(error))
    if max_hidden >= 5e-5 or max_logit >= 2e-4:
        raise AssertionError(f'Cube symmetry gate: hidden={max_hidden}, logits={max_logit}')
    return dict(actions=len(rotations),hidden_max_relative_rms=max_hidden,max_absolute_logit_difference=max_logit)


def train(args, config, device):
    root, source = args.out, args.source
    protocol_path = root/'protocol.json'
    protocol = read(protocol_path)
    ready = read(root/'ready.json')
    if (digest(protocol_path) != ready['protocol_sha256'] or config != protocol['config']
            or any(digest(ROOT/file) != expected for file,expected in protocol['code_sha256'].items())):
        raise ValueError('Source training differs from its frozen protocol')
    output = root/f'source_{source}'
    output.mkdir(exist_ok=True)
    if (output/'complete.json').exists():
        if digest(output/'best.pt') != read(output/'complete.json')['checkpoint_sha256']:
            raise ValueError('Completed checkpoint checksum differs')
        return
    seed = config['seeds'][source]
    seed_everything(seed)
    classes = protocol['task_ids'][source]
    settings = config['training']
    options = dict(batch_size=settings['batch_size'],workers=settings['workers'])
    data = {}
    for split,members in protocol['members'].items():
        path = root/f'{split}.npy'
        if digest(path) != ready['voxel_sha256'][split]:
            raise ValueError(f'Cached {split} voxels changed')
        data[split] = Voxels(path,members,classes)
    lookup = torch.full((len(protocol['labels']),),-1,dtype=torch.long)
    lookup[classes] = torch.arange(len(classes))

    def local_labels(batches):
        for voxels, labels in batches:
            yield voxels, lookup[labels]

    sampler = torch.Generator().manual_seed(seed+1)
    training = loader(data['train'], generator=sampler, **options)
    validation = loader(data['validation'], **options)
    model = CubeResNet(**config['model'],classes=classes).to(device)
    probe = torch.stack([data['validation'][i][0] for i in range(2)]).to(device)
    actions = [('identity',lambda x:x)]
    write_json(output/'gate.json', dict(**symmetry_gate(model,probe),
        trainable_parameters=sum(p.numel() for p in model.parameters()),runtime=dict(runtime(device), group_order=model.order)))
    optimizer = classification_optimizer(model,settings)
    history, best = [], float('inf')
    context = dict(config=config, source=source,seed=seed, class_ids=classes,
                   protocol_sha256=ready['protocol_sha256'])
    last, selected = output/'last.pt',output/'best.pt'
    if last.exists():
        saved = torch.load(last,weights_only=True,map_location='cpu')
        if any(saved[key] != value for key,value in context.items()):
            raise ValueError('Resume state differs from the training protocol')
        model.load_state_dict(saved['state_dict'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        sampler.set_state(saved['sampler_rng'])
        history,best = saved['history'],saved['best']
    for epoch in range(len(history)+1,settings['epochs']+1):
        start = time.perf_counter()
        lr = epoch_learning_rate(optimizer,settings,epoch)
        torch.backends.cudnn.allow_tf32 = settings['train_tf32'] and device.type=='cuda'
        stats = train_epoch(model, local_labels(training), optimizer, device, lambda x,_:x, None)
        torch.backends.cudnn.allow_tf32 = False
        metrics = evaluate_task(model,local_labels(validation),device,actions)
        history.append(dict(epoch=epoch,training=stats,validation=metrics,learning_rate=lr,
                            seconds=time.perf_counter()-start))
        metadata = dict(**context, epoch=epoch, validation=metrics)
        if metrics['cross_entropy'] < best:
            best = metrics['cross_entropy']
            save_checkpoint(selected,model,metadata)
        save_checkpoint(last,model,dict(**metadata, history=history,best=best,
                                       optimizer=optimizer.state_dict(),sampler_rng=sampler.get_state()))
        write_json(output/'history.json',history)
        print(f'source {source} epoch {epoch}: train={stats["accuracy"]:.4f} '
              f'validation={metrics["accuracy"]:.4f} seconds={history[-1]["seconds"]:.1f}',flush=True)
    saved = torch.load(selected,weights_only=True,map_location='cpu')
    model.load_state_dict(saved['state_dict'],strict=True)
    validation_metrics = evaluate_task(model,local_labels(validation),device,actions)
    if abs(validation_metrics['cross_entropy']-best) > 1e-6:
        raise AssertionError('Selected checkpoint did not reproduce its validation loss')
    write_json(output/'complete.json',dict(epoch=saved['epoch'],validation=validation_metrics,
        checkpoint_sha256=digest(selected),last_sha256=digest(last),symmetry=symmetry_gate(model,probe),
        test_evaluated=False, strict_reload=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','train'))
    parser.add_argument('--config',type=Path,default=Path('configs/modelnet40/pilot.json'))
    parser.add_argument('--archive',type=Path,default=Path('data/modelnet40/ModelNet40.zip'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source',type=int,choices=(0,1),default=0)
    parser.add_argument('--reuse-voxels',type=Path)
    parser.add_argument('--prepare-workers',type=int,default=6)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config=read(args.config)
    if args.stage=='prepare':
        prepare(args,config)
    else:
        train(args,config,select_device(args.device))
