from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import Subset

from common.checksums import digest
from merging.reconstruction import fit_decoder, reconstruction_error
from evaluation.protocol import accuracy_metrics
from evaluation.volumetric import loaded_maps, raw_outputs
from merging.volumetric.modelnet40 import EvaluationVoxels, load_source
from merging.planar.regular_ward import match_partition
from evaluation.matching.provenance import partition_digest, partition_memberships
from merging.planar.zipit import ZipMap, recalibrate_batch_norm
from merging.volumetric.merge import Merged, audit_maps, invariant_moment, moments, pearson
from training.volumetric.cube import act, rotate, rotation_group
from training.volumetric.runtime import loader


@torch.inference_mode()
def measure(model, batches, tasks, group_name, rotations):
    labels = torch.cat([y for _, y in batches])
    heads = zip(*(raw_outputs(model(x)) for x, _ in batches))
    metrics = accuracy_metrics(tuple(torch.cat(head).cpu() for head in heads), labels, tasks)
    probe = torch.cat([x for x, _ in batches[:2]])[:16]
    totals = {}
    for images in probe.split(2):
        baseline = {}
        model(images, baseline)
        for index, rotation in enumerate(rotations):
            trace = {}
            model(rotate(images, rotation), trace)
            for key, feature in baseline.items():
                expected = act(feature, index, group_name)
                residual, norm = totals.get((index, key), (0., 0.))
                totals[index, key] = (residual + float((trace[key] - expected).square().sum()),
                                      norm + float(expected.square().sum()))
    return metrics, max((error / max(norm, 1e-24))**.5 for error, norm in totals.values())


def rel_error(record, mapping):
    return reconstruction_error(record['product']/record['count'],
                                mapping.merge.double(), mapping.unmerge.double())


def evaluate(case, read, *, ward_statistics=None):
    source, standing = Path(case['source']), Path(case['validation'])
    cache = Path(case['test_cache'])
    frozen = read(source/'protocol.json')
    source_hash = digest(source/'protocol.json')
    protocol = read(standing/'protocol.json')
    config, tasks = frozen['config'], frozen['task_ids']
    group, rotations = rotation_group(config['model']['group_name'])
    group_name = group.name
    assert group_name == case['group']
    depth = case['depth']
    assert depth == protocol['shared_blocks'] == sum(config['model']['blocks']) == 6
    assert protocol['training_protocol_sha256'] == source_hash and protocol['task_ids'] == tasks
    assert protocol['split'] == 'validation' and not protocol['test_evaluated']
    test_spec = read(cache/'protocol.json')
    ready = read(cache/'ready.json')
    assert ready['protocol_sha256'] == digest(cache/'protocol.json')
    assert ready['voxel_sha256'] == digest(cache/'test.npy')
    for key, expected in (('archive_sha256', frozen['archive_sha256']), ('labels', frozen['labels']),
                          ('voxelization', config['voxelization'])):
        assert test_spec[key] == expected
    assert not set(protocol['calibration_rows']) & set(protocol['normalization_rows'])
    for split in ('train', 'validation'):
        assert digest(source/f'{split}.npy') == protocol['voxel_sha256'][split]
    classes = sorted(sum(tasks, []))
    assert classes == list(range(40))
    train = EvaluationVoxels(source/'train.npy', frozen['members']['train'], classes)
    valid = EvaluationVoxels(source/'validation.npy', frozen['members']['validation'], classes)
    test = EvaluationVoxels(cache/'test.npy', test_spec['members'], classes)
    assert len(test) == 2468
    image = valid[0][0][None].cuda()
    device = torch.device('cuda')
    models, hashes, _ = zip(*(load_source(source, i, config, ids, source_hash, device, image)
                              for i, ids in enumerate(tasks)))
    hashes = list(hashes)
    assert hashes == protocol['source_sha256']
    diagnostics = read(standing/'map_diagnostics.json')
    maps_path, moments_path = standing/'maps.pt', standing/'moments.pt'
    maps_hash = digest(maps_path)
    assert diagnostics['maps_sha256'] == maps_hash
    assert diagnostics['moments_sha256'] == digest(moments_path)
    variants = loaded_maps(maps_path)
    records = torch.load(moments_path, weights_only=True, map_location='cpu')
    batch_size = protocol['batch_size']
    norm_ids = protocol['normalization_rows']
    norm = loader(Subset(train, norm_ids), batch_size)
    # Match the number of calibration shapes, drawing rows from official validation.
    validation_subset = Subset(valid, range(min(len(valid), len(protocol['calibration_rows']))))
    heldout = moments(models, loader(validation_subset, batch_size), device, protocol['spatial_samples'],
                      protocol['seed'], depth, sample_depth=depth)
    assert set(records) == set(heldout) and len(records) == 9
    batches = [(x.cuda(), y) for x, y in loader(test, batch_size)]
    alternative = 'ward_group_balanced' if ward_statistics is not None else 'zipit_rule'
    for criterion in ('ward', alternative):
        rule = 'ward' if criterion == 'ward_group_balanced' else criterion
        anchors, fits = {}, {}
        if criterion == 'ward':
            anchors, fits = variants['regular'], variants['regular_fit']
        else:
            for name, record in records.items():
                matching_record = ward_statistics(record, group) if criterion == 'ward_group_balanced' else record
                corr = pearson(matching_record)
                target = len(variants['regular'][name].merge)
                anchor = match_partition(corr, target, group=group, criterion=rule, alpha=.3)
                raw = record['product'] / record['count']
                m, u, info = fit_decoder(invariant_moment(raw, group), anchor.unmerge.double(),
                                         ridge=protocol['ridge'])
                audit_maps(anchor.merge.double(), anchor.unmerge.double(), True, group)
                audit_maps(m, u, True, group)
                anchors[name], fits[name] = anchor, ZipMap(m.float(), u.float(), info)
                print(group_name, case['pair'], criterion, name, flush=True)
        for fit, maps in ((False, anchors), (True, fits)):
            model = Merged(models, maps, anchors, depth, True).requires_grad_(False)
            method = 'equizipit_fit' if fit else 'equizipit'
            if criterion == 'ward':
                expected = read(Path(case['references'][method]))
                assert expected['split'] == 'test' and expected['test_evaluated']
            if criterion == 'ward' and ward_statistics is None:
                # Score the existing Ward checkpoints under the same test and probe code.
                path = standing/f'{method}.pt'
                assert expected['checkpoint_sha256'] == digest(path)
                state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
                assert state['source_sha256'] == hashes and state['maps_sha256'] == maps_hash
                model.load_state_dict(state['state_dict'], strict=True)
                del state
            else:
                with torch.no_grad():
                    recalibrate_batch_norm(model, norm, device, len(norm_ids), rotations=False)
            metrics, hidden = measure(model.eval(), batches, tasks, group_name, rotations)
            assert hidden < 2e-5, hidden
            if criterion == 'ward':
                for field in metrics:
                    assert abs(metrics[field] - expected[field]) <= .0025, (field, metrics[field], expected[field])
            row = dict(criterion=criterion, fit=fit, source_sha256=hashes, test_examples=len(test),
                       hidden_relative_rms=hidden, interfaces=len(records),
                       calibration_error=mean(rel_error(r,maps[k]) for k,r in records.items()),
                       heldout_error=mean(rel_error(r,maps[k]) for k,r in heldout.items()),
                       partition_sha256=partition_digest([anchors[k] for k in records]),
                       moments_sha256=diagnostics['moments_sha256'],
                       **metrics)
            if ward_statistics is not None:
                row['partition_memberships'] = partition_memberships([anchors[k] for k in records])
            yield row
