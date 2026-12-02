"""Isolate cube-group matching, fitted decoding, and merge depth on validation."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from common.reconstruction import fit_decoder, reconstruction_error
from common.runtime import seed_everything, select_device, write_json
from training.volumetric.cube import GROUP, ORDER
from common.checksums import digest
from merging.volumetric.merge import Merged, audit_maps, invariant_moment, pearson
from training.volumetric.runtime import loader
from evaluation.volumetric import classification, loaded_maps, scores
from experiments.planar.regular_ward import match_partition
from merging.planar.zipit import ZipMap, recalibrate_batch_norm
from experiments.modelnet40.run import read
from experiments.modelnet40.standing import EvaluationVoxels, load_source


def fit_maps(records, anchors, strength, ridge, keep_encoder=False):
    maps = {}
    for site, a in anchors.items():
        record = records[site]
        q = invariant_moment(record['product'] / record['count'])
        m, u, info = fit_decoder(q, a.unmerge, strength, ridge)
        if keep_encoder:
            m = a.merge.double()
        info.update(audit_maps(m, u, True), actual_reconstruction_error=reconstruction_error(q, m, u))
        maps[site] = ZipMap(m.float(), u.float(), info)
    return maps


@torch.inference_mode()
def accuracy(model, batches, tasks, device):
    all_predictions, all_labels = [], []
    for x, y in batches:
        logits = tuple(z.cpu() for z in model(x.to(device)))
        _, _, pred = scores(logits, y, tasks, 'specialist')
        all_predictions.append(pred)
        all_labels.append(y)
    return classification(torch.cat(all_predictions), torch.cat(all_labels), sorted(sum(tasks, [])))


@torch.inference_mode()
def head_oracle(models, maps, site, batches, tasks, device):
    """Compress frozen features once and decode them before the original heads."""
    m, u = maps[site].merge.to(device), maps[site].unmerge.to(device)

    def evaluate(x):
        traces = [{}, {}]
        for model, trace in zip(models, traces):
            model(x, trace)
        features = torch.cat([trace[site].mean((-3, -2, -1)) for trace in traces], 1)
        decoded = (features @ m.T @ u.T).chunk(2, 1)
        return tuple(model.head(z.reshape(len(z), -1, ORDER).mean(2))
                     for model, z in zip(models, decoded))

    return accuracy(evaluate, batches, tasks, device)


def run(args):
    device = select_device(args.device)
    source, standing, output = args.source, args.standing, args.output
    p, frozen = read(standing/'protocol.json'), read(source/'protocol.json')
    d = read(standing/'map_diagnostics.json')
    for file, sha in ((source/'protocol.json', p['training_protocol_sha256']),
                      (standing/'maps.pt', d['maps_sha256']),
                      (standing/'moments.pt', d['moments_sha256'])):
        if digest(file) != sha:
            raise ValueError(f'Artifact changed: {file}')
    tasks = p['task_ids']
    labels = sorted(sum(tasks, []))
    data = {}
    for split in ('train', 'validation'):
        file = source/f'{split}.npy'
        if digest(file) != p['voxel_sha256'][split]:
            raise ValueError(f'Artifact changed: {file}')
        data[split] = EvaluationVoxels(file, frozen['members'][split], labels)
    count = len(p['normalization_rows'])
    norm = loader(Subset(data['train'], p['normalization_rows']), p['batch_size'])
    val = loader(data['validation'], p['batch_size'])
    day = data['validation'][0][0][None].to(device)
    models, hashes, _ = zip(*(load_source(source, i, frozen['config'], task,
                             p['training_protocol_sha256'], device, day) for i, task in enumerate(tasks)))
    if list(hashes) != p['source_sha256']:
        raise ValueError('Standing checkpoints differ from the current source checkpoints')
    maps = loaded_maps(standing/'maps.pt')
    records = torch.load(standing/'moments.pt', weights_only=True, map_location='cpu')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'protocol.json', dict(standing_protocol_sha256=digest(standing/'protocol.json'),
               source_sha256=list(hashes), maps_sha256=d['maps_sha256'], moments_sha256=d['moments_sha256'],
               diagnostic_sha256=digest(Path(__file__)), split='validation', test_evaluated=False))
    depth = p['shared_blocks']
    final = f'block.{depth-1}'
    q = invariant_moment(records[final]['product'] / records[final]['count'])
    x = q.reshape(len(q)//ORDER, ORDER, len(q)//ORDER, ORDER).mean((1, 3))
    write_json(output/'final_feature_energy.json', dict(invariant_fraction=float(ORDER*x.trace()/q.trace()),
               scalar_orientation_only_cluster_fraction=float(sum(
                   len(set(ids // ORDER)) == 1 for ids in
                   (column.nonzero().flatten().numpy() for column in maps['scalar'][final].unmerge.T)
                   if len(ids) > 1) / int((maps['scalar'][final].unmerge.sum(0) > 1).sum()))))
    regular = maps['regular']
    pearson_maps = {site: match_partition(pearson(r), len(r['sum'])//2,
                   group=GROUP, criterion='average_pearson') for site, r in records.items()}
    for m in pearson_maps.values():
        audit_maps(m.merge.double(), m.unmerge.double(), True)
    variants = [
        ('ward', regular, regular, True, depth, True),
        ('ward_fit', maps['regular_fit'], regular, True, depth, True),
        ('scalar', maps['scalar'], maps['scalar'], False, depth, False),
        ('scalar_fit', maps['scalar_fit'], maps['scalar'], False, depth, False),
        ('pearson', pearson_maps, pearson_maps, True, depth, True),
        ('ward_quarter_fit', fit_maps(records, regular, .25, p['ridge']), regular, True, depth, True),
        ('ward_fixed_encoder', fit_maps(records, regular, 1., p['ridge'], True), regular, True, depth, True),
    ]
    for cut in (2, 4):
        for name, key, anchor, structured in (('ward', 'regular', 'regular', True),
                                              ('ward_fit', 'regular_fit', 'regular', True),
                                              ('scalar_fit', 'scalar_fit', 'scalar', False)):
            variants.append((f'{name}_blocks_{cut}', maps[key], maps[anchor], structured, cut, True))
    rows = {}
    for name, chosen, anchor, structured, cut, merged_eval in variants:
        row = dict(shared_blocks=cut)
        if cut == depth:
            row['head_oracle'] = head_oracle(models, chosen, final, val, tasks, device)
        if merged_eval:
            model = Merged(models, chosen, anchor, cut, structured).requires_grad_(False)
            with torch.no_grad():
                recalibrate_batch_norm(model, norm, device, count, rotations=False)
            row['merged'] = accuracy(model.eval(), val, tasks, device)
        rows[name] = row
        write_json(output/'results.json', rows)
        print(name, {key: value['accuracy'] for key, value in row.items() if isinstance(value, dict)}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'standing', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(parser.parse_args())
