"""Compare Ward and average-link Pearson with the frozen CIFAR source pairs."""
import argparse
import json
from pathlib import Path

import torch

from common.runtime import seed_everything, write_json
from experiments import cifar_campaign as campaign
from experiments.planar import residual_merging as r
from experiments.planar.regular_ward import match_partition
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import recalibrate_batch_norm

CRITERIA = ('ward', 'average_pearson')
COHORTS = ('C4', 'D4')


def read(path):
    return json.loads(path.read_text())


def relative_raw_error(record, mapping):
    """Squared error of U M x divided by squared norm of unmerged x."""
    moment = record['product'].double()
    merge, unmerge = mapping.merge.double(), mapping.unmerge.double()
    projected = merge @ moment
    error = moment.trace() - 2 * (projected * unmerge.T).sum()
    error += ((projected @ merge.T) * (unmerge.T @ unmerge)).sum()
    return float(error.clamp_min(0) / moment.trace())


def partition_results(records, cohort, output):
    """Build identical candidate families, differing only in their priority."""
    columns = {(family, criterion): [] for family in ('scalar', 'regular') for criterion in CRITERIA}
    diagnostics = []
    for index, record in enumerate(records):
        corr, _, info = r.study.similarities(record, cohort)
        target = len(corr) // 2
        row = dict(interface=index, **info)
        for family, criterion in columns:
            structured = family == 'regular'
            anchor = match_partition(corr, target, group_name=cohort if structured else None,
                                     criterion=criterion)
            if structured:
                anchor = r.canonical_regular_map(anchor, cohort)
            membership = anchor.unmerge.double()
            loss = corr.trace() - ((membership.T @ corr.double()) * anchor.merge.double()).sum()
            row[f'{family}_{criterion}'] = dict(
                calibration_sse_per_coordinate=float(loss / len(corr)),
                calibration_relative_raw_error=relative_raw_error(record, anchor),
                largest_cluster=int(membership.sum(0).max()),
            )
            columns[family, criterion].append(anchor)
        diagnostics.append(row)
        print(f'{cohort} interface {index + 1}/{len(records)}', flush=True)
    write_json(output / 'calibration.json', diagnostics)
    return columns


def evaluate(source_root, config, pair, output, records, anchors):
    group = config['cohort']
    _, sources, hashes = campaign.load_sources(source_root, config, pair)
    cal, val, ids, split = campaign.calibration(config)
    protocol = read(source_root / 'maps' / f'pair_{pair}' / 'protocol.json')
    assert hashes == protocol['sources'] and ids == protocol['calibration_indices']
    assert split['validation'] == protocol['split']['validation']
    assert ids[:1024] == protocol['fitting_indices']
    heldout = r.collect_backbone_statistics(sources, val, 'cuda', 1024, 512)
    views = [transform for _, transform in symmetry_actions(group)]
    probe = next(iter(cal))[0][:2].cuda()
    rows = []
    for (family, criterion), equal in anchors.items():
        structured = family == 'regular'
        actions = [r.quotient_actions(m.unmerge, group) for m in equal] if structured else None
        ridge = config['merging']['relative_ridge']
        if structured:
            fitted = [r.fit_equivariant_decoder(record, anchor, group, 1., ridge)
                      for record, anchor in zip(records, equal)]
            for mapping in equal + fitted:
                r.regular_map_audit(mapping, group)
        else:
            fitted = r.fit_scalar_maps(records, equal, ridge, partition_name=criterion, group_name=group)
        for fit, maps in (('mean_copy', equal), ('fitted', fitted)):
            path = output / f'{family}_{criterion}_{fit}.json'
            if path.exists():
                rows.append(read(path))
                continue
            # Use each condition's own mean map for BN affine initialization.
            if structured:
                variants, method = dict(regular_equal=equal, regular_full=maps), 'regular_full'
            else:
                variants, method = dict(official_scalar=equal, scalar_fit_full=maps), 'scalar_fit_full'
            model = campaign.make_model(config, sources, variants, actions, method, 9)
            with torch.inference_mode():
                campaign.optimize_shortcuts(model)
                recalibrate_batch_norm(model, cal, 'cuda', 4096, input_actions=views)
                model.eval()
                hidden = campaign.hidden(model, probe, group, actions)['relative_rms'] if structured else None
                metrics, _ = campaign.evaluate(model, val, group)
            if structured:
                assert hidden < 2e-5 and metrics['mean_invariance_error'] < 1e-8
            row = dict(cohort=group, pair=pair, shared_blocks=9, family=family, criterion=criterion,
                       fit=fit, **metrics, hidden_relative_rms=hidden, source_sha256=hashes,
                       heldout_relative_raw_error=[relative_raw_error(record, mapping)
                                                   for record, mapping in zip(heldout, maps)],
                       test_evaluated=False)
            write_json(path, row)
            rows.append(row)
            del model
    write_json(output / 'results.json', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=Path('results/paper_cifar_20261124'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort', choices=COHORTS, required=True)
    parser.add_argument('--pair', type=int, choices=range(5), required=True)
    parser.add_argument('--calibration-only', action='store_true')
    args = parser.parse_args()
    seed_everything(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output / args.cohort / f'pair_{args.pair}'
    output.mkdir(parents=True, exist_ok=True)
    root = args.campaign / args.cohort
    config = read(root / 'config.json')
    assert config['cohort'] == args.cohort
    map_root = root / 'maps' / f'pair_{args.pair}'
    assert read(map_root / 'complete.json')['passed']
    records = torch.load(map_root / 'moments.pt', map_location='cpu', weights_only=True)
    anchors = partition_results(records, args.cohort, output)
    if not args.calibration_only:
        evaluate(root, config, args.pair, output, records, anchors)


if __name__ == '__main__':
    main()
