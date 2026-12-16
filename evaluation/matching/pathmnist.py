from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import Subset

from evaluation.reconstruction import relative_raw_error
from evaluation.protocol import accuracy_metrics
from training import cifar10 as campaign, pathmnist as pathdata
from merging import pathmnist as standing
from merging.planar import residual_merging as residual
from common.finite_group import planar_group
from merging.planar.regular_ward import match_partition
from evaluation.matching.provenance import partition_digest, partition_memberships
from common.checksums import digest
from merging.planar.zipit import recalibrate_batch_norm
from training.planar.runtime import symmetry_actions


def evaluate(case, read, *, ward_statistics=None):
    group = case['group']
    source, reference = Path(case['source']), Path(case['standing'])
    trained = read(source/'protocol.json')
    protocol = read(reference/'protocol.json')
    archive_path = Path('data/pathmnist/pathmnist.npz')
    assert pathdata.digest(source/'protocol.json') == protocol['training_protocol_sha256']
    assert pathdata.digest(archive_path) == protocol['archive_sha256']
    assert trained['class_partition'] == protocol['class_partition']
    config = trained['config']
    originals, hashes, _ = standing.load_sources(source, group, trained)
    assert hashes == protocol['source_sha256']
    sources = list(originals.values())
    paper_rows = {row['method']: row for row in read(Path(case['test_results']))}
    assert all(row['source_sha256'] == hashes for row in paper_rows.values() if row['method'] in
               ('equizipit', 'equizipit_fit'))
    with np.load(archive_path, allow_pickle=False) as archive:
        train, valid, test = [
            pathdata.Specialist(*pathdata.official_split(archive, split), list(range(9)),
                                trained['normalization'])
            for split in ('train', 'val', 'test')
        ]
    training = config['training']
    norm = pathdata.batches(Subset(train, protocol['normalization_rows']), training)
    records = torch.load(reference/'moments.pt', weights_only=True, map_location='cpu')
    heldout = residual.collect_backbone_statistics(
        sources, pathdata.batches(valid, training), 'cuda', 1024, rotations=False)
    assert len(records) == len(heldout) == 12
    saved = torch.load(reference/'maps.pt', weights_only=True, map_location='cpu')['variants']
    representation = planar_group(group)
    spatial = tuple(action for _, action in symmetry_actions(group))
    batches = [(x.cuda(), y) for x, y in pathdata.batches(test, training)]
    labels = torch.cat([y for _, y in batches])
    assert len(labels) == len(test) == 7180
    probe = batches[0][0][:16]
    tasks = [trained['class_partition'][key] for key in ('a', 'b')]
    alternative = 'ward_group_balanced' if ward_statistics is not None else 'zipit_rule'
    for criterion in ('ward', alternative):
        rule = 'ward' if criterion == 'ward_group_balanced' else criterion
        anchors = []
        for record in records:
            matching_record = ward_statistics(record, representation) if criterion == 'ward_group_balanced' else record
            correlation = residual.study.similarities(matching_record, group)[0]
            match = match_partition(correlation, len(correlation)//2, group_name=group, criterion=rule, alpha=.3)
            anchors.append(residual.canonical_regular_map(match, group))
        actions = [residual.quotient_actions(mapping.unmerge, group) for mapping in anchors]
        fitted = [residual.fit_equivariant_decoder(record, anchor, group, 1.,
                   protocol['settings']['relative_ridge']) for record, anchor in zip(records, anchors)]
        for fit, key, maps in ((False, 'regular_equal', anchors), (True, 'regular_full', fitted)):
            for i, mapping in enumerate(maps):
                residual.regular_map_audit(mapping, group)
                if criterion == 'ward':
                    for field in ('merge', 'unmerge'):
                        torch.testing.assert_close(getattr(mapping, field), saved[key][i][field])
            model = campaign.make_model(dict(cohort=group), sources,
                        dict(regular_equal=anchors, regular_full=maps), actions, 'regular_full', 9)
            campaign.optimize_shortcuts(model)
            recalibrate_batch_norm(model, norm, 'cuda', 4096, input_actions=spatial[:1])
            model.eval()
            with torch.inference_mode():
                logits = torch.cat([model(x).cpu() for x, _ in batches])
                hidden = standing.hidden(model, probe, representation, spatial)['max_relative_rms']
            assert hidden < 2e-5
            metrics = accuracy_metrics(logits.split(list(map(len, tasks)), dim=-1), labels, tasks)
            if criterion == 'ward':
                expected = paper_rows['equizipit_fit' if fit else 'equizipit']
                assert expected['split'] == 'test'
                for field in metrics:
                    assert abs(metrics[field] - expected[field]) <= .0025, (field, metrics[field], expected[field])
            row = dict(criterion=criterion, fit=fit, source_sha256=hashes, test_examples=len(labels),
                       hidden_relative_rms=hidden, interfaces=len(records),
                       calibration_error=mean(relative_raw_error(r,m) for r,m in zip(records,maps)),
                       heldout_error=mean(relative_raw_error(r,m) for r,m in zip(heldout,maps)),
                       partition_sha256=partition_digest(anchors), moments_sha256=digest(reference/'moments.pt'),
                       **metrics)
            if ward_statistics is not None:
                row['partition_memberships'] = partition_memberships(anchors)
            yield row
