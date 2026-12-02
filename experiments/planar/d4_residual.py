"""Frozen D4 full-backbone confirmation; no tuning, test access, or job submission."""
import argparse
import json
from pathlib import Path
import statistics

import torch
from torch.utils.data import DataLoader, TensorDataset, Subset

from common.runtime import inference_flops, save_checkpoint, seed_everything, write_json
from common.zipit_reference import audit_resnet_transport
from experiments.planar import residual_merging as r
from experiments.planar import task_study as study
from experiments.planar.residual import build_residual_model, load_config
from training.planar.runtime import checkpoint_sha256, symmetry_actions, make_loader
from experiments.planar.orbit_merging import orbit_ward, quotient_actions, scalar_ward
from merging.planar.zipit import recalibrate_batch_norm

GROUP = 'D4'
METHODS = ('official_scalar', 'scalar_fit_full', 'ward_fit_full', 'regular_equal', 'regular_full')


def verify_launch(launch):
    manifest = json.loads((launch / 'study.json').read_text())
    for name, digest in manifest['implementation_sha256'].items():
        if checkpoint_sha256(Path(name)) != digest:
            raise ValueError(f'Implementation changed after launch: {name}')
    if checkpoint_sha256(launch / 'config.json') != manifest['config_sha256']:
        raise ValueError('Frozen config changed')
    config = load_config(launch / 'config.json')
    if config['training']['group'] != GROUP or tuple(config['merging']['methods']) != METHODS:
        raise ValueError('Wrong study group or methods')
    return config


@torch.inference_mode()
def hidden_checks(model, images, actions):
    """Audit all residual branches, additions and nonlinearities under all 8 actions."""
    sites = [('stem', model.stem, 0), ('final_relu', model.final_relu, 2)]
    for i, block in enumerate(model.blocks):
        stage = i // 2
        incoming = stage - 1 if i in (2, 4) else stage
        sites.extend((f'block{i+1}/{name}', getattr(block, name), index) for name, index in (
            ('bn1', incoming), ('relu1', incoming), ('conv1', 3+i), ('bn2', 3+i),
            ('relu2', 3+i), ('conv2', stage), ('shortcut', stage)))
        sites.append((f'block{i+1}/output', block, stage))
    values, handles = {}, []
    for name, module, _ in sites:
        handles.append(module.register_forward_hook(
            lambda _m, _i, output, key=name: values.__setitem__(key, output.detach().clone())))
    try:
        model(images)
        reference = dict(values)
        rows = []
        for g, (_, transform) in enumerate(symmetry_actions(GROUP)):
            model(transform(images))
            for name, _, index in sites:
                expected = torch.einsum('ij,bjhw->bihw', actions[index][g].to(images), transform(reference[name]))
                rows.append(dict(site=name, element=g, relative_rms=float(
                    (values[name]-expected).norm()/expected.norm().clamp_min(1e-12))))
        return dict(relative_rms=max(row['relative_rms'] for row in rows), sites=len(sites), actions=8, rows=rows)
    finally:
        for handle in handles:
            handle.remove()


def verify_predictions(metrics, predictions):
    """Recompute task and official per-head-softmax joint scores from saved outputs."""
    logits, labels = predictions['logits'], predictions['labels']
    if logits.shape != (len(labels), 8, 10) or not torch.isfinite(logits).all():
        raise AssertionError('Invalid eight-action predictions')
    probabilities = torch.cat([logits[..., :5].softmax(-1), logits[..., 5:].softmax(-1)], -1)
    scores = dict(joint_accuracy=((probabilities + 2).argmax(-1) == labels[:, None]).double().mean().item())
    for i, task in enumerate(('a', 'b')):
        selected = labels // 5 == i
        scores[f'task_{task}_accuracy'] = (logits[selected, :, i*5:(i+1)*5].argmax(-1)
            == (labels[selected] % 5)[:, None]).double().mean().item()
    scores['mean_task_accuracy'] = (scores['task_a_accuracy'] + scores['task_b_accuracy']) / 2
    for name, value in scores.items():
        if abs(value - metrics[name]) > 1e-12:
            raise AssertionError(f'Saved prediction metric differs: {name}')


def evaluate_methods(config, native, sources, cal, validation, images, output, examples, reset_examples,
                     duplicate_diagnostics=True):
    """Identical sources/moments/BN policy for all five fixed methods."""
    device = images.device
    checks = r.backbone_checks(native, sources, images)
    audit = audit_resnet_transport(r.transport_conv, r.transport_norm)
    if not audit['all_passed']:
        raise AssertionError('Official scalar transport audit failed')
    write_json(output / 'official_graph_audit.json', audit)
    unmerged = study.SourcePair(sources).to(device).eval()
    metrics, predictions = study.evaluate(unmerged, validation, device, group_name=GROUP)
    verify_predictions(metrics, predictions)
    torch.save(predictions, output / 'unmerged_predictions.pt')
    write_json(output / 'unmerged_metrics.json', dict(**metrics, **study.resources(unmerged),
        native_source_parameters=[sum(p.numel() for p in source.parameters() if p.requires_grad) for source in native],
        inference_flops=inference_flops(unmerged, images[:1])))
    # Exact uncompressed transport must also reproduce all validation predictions.
    maps = r.backbone_control_maps(sources[0], True)
    widened = r.ResidualBackboneMerge(sources, maps, [quotient_actions(m.unmerge, GROUP) for m in maps]).to(device).eval()
    _, recovered = study.evaluate(widened, validation, device, group_name=GROUP)
    torch.testing.assert_close(recovered['logits'], predictions['logits'], atol=6e-5, rtol=5e-4)
    checks['uncompressed_validation_predictions'] = True
    del widened, recovered
    records = r.collect_backbone_statistics(sources, cal, device, examples,
        config['merging']['samples_per_batch'], 'output')
    torch.save(records, output / 'activation_statistics.pt')
    variants, actions = r.benchmark_maps(records, config['merging'], matched=True, group_name=GROUP)
    torch.save({name: [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
                for name, maps in variants.items()}, output / 'maps.pt')
    write_json(output / 'map_checks.json', {name: [r.regular_map_audit(m, GROUP) for m in variants[name]]
        for name in ('regular_equal', 'regular_full')})
    duplicates = {}
    if duplicate_diagnostics:
        for name, matcher in (('official', None), ('scalar_ward', scalar_ward),
            ('regular', lambda corr, width: r.canonical_regular_map(
                orbit_ward(corr, width, regular_only=True, group_name=GROUP), GROUP))):
            duplicates[name] = study.automatic_duplicate_audit(records, config['merging']['alpha'],
                [config['merging']['beta']], group_name=GROUP, matching=matcher)
        write_json(output / 'duplicate_checks.json', duplicates)
    rows = []
    for method in METHODS:
        print(f'Evaluating {method}', flush=True)
        model = r.benchmark_model(sources, variants, method, 6, actions).to(device)
        seen = recalibrate_batch_norm(model, cal, device, reset_examples,
            input_actions=[action for _, action in symmetry_actions(GROUP)])
        model.eval()
        path = output / f'{method}.pt'
        save_checkpoint(path, model, dict(method=method, shared_blocks=6, config=config, group=GROUP))
        restored = r.benchmark_model(sources, variants, method, 6, actions).to(device)
        restored.load_state_dict(torch.load(path, map_location=device, weights_only=True)['state_dict'], strict=True)
        restored.eval()
        with torch.inference_mode():
            for _, transform in symmetry_actions(GROUP):
                torch.testing.assert_close(restored(transform(images)), model(transform(images)), atol=3e-5, rtol=3e-4)
        structured = method.startswith('regular_')
        diagnostic_actions = actions if structured else [r.regular_actions(len(m.merge), GROUP) for m in variants[method]]
        hidden = hidden_checks(restored, images, diagnostic_actions)
        metrics, predictions = study.evaluate(restored, validation, device, group_name=GROUP)
        torch.save(predictions, output / f'{method}_predictions.pt')
        verify_predictions(metrics, torch.load(output / f'{method}_predictions.pt', weights_only=True))
        head_error = max(float((head.weight.detach() @ action.to(head.weight)-head.weight.detach()).abs().max())
            for head in restored.heads for action in actions[2]) if structured else None
        if structured and (hidden['relative_rms'] > 2e-5 or metrics['mean_invariance_error'] > 1e-8 or head_error > 2e-5):
            raise AssertionError(f'{method} broke D4 equivariance: hidden={hidden["relative_rms"]}, head={head_error}')
        if hasattr(restored, 'sources') or hasattr(restored, 'suffixes'):
            raise AssertionError('Full merge retains source backbones')
        row = dict(method=method, shared_blocks=6, normalization_condition='baseline', group=GROUP,
            equivariance_guaranteed=structured, strict_reload_passed=True, retained_source_backbones=False,
            bn_reset_examples=seen, hidden_equivariance=hidden, head_intertwiner_max_error=head_error,
            prediction_accuracies_verified=True, **metrics, **study.resources(restored),
            inference_flops=inference_flops(restored, images[:1]))
        if duplicates:
            row['partition_duplicate_diagnostic'] = r.partition_duplicate_status(duplicates, method)
        rows.append(row)
        write_json(output / 'results.json', rows)
        del restored, model
    write_json(output / 'structural_checks.json', checks)
    return rows


def synthetic_gate(output, device):
    """Small actual residual pipeline: native, export, match, fit, reset, reload, evaluate."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    seed_everything(197)
    config = load_config(Path('configs/cifar10/stage3_residual_d4_matched.json'))
    config['architecture']['fields'] = [1, 2, 4]
    config['merging']['samples_per_batch'] = 64
    native = [build_residual_model(config['architecture'], group=GROUP)[0].to(device).eval() for _ in range(2)]
    sources = [r.TensorResidual(source).to(device).eval() for source in native]
    images = torch.randn(10, 3, 33, 33)
    loader = DataLoader(TensorDataset(images, torch.arange(10)), batch_size=5)
    rows = evaluate_methods(config, native, sources, loader, loader, images[:2].to(device), output, 10, 10)
    write_json(output / 'complete.json', dict(all_passed=True, synthetic=True, rows=len(rows), test_evaluated=False))


def run(launch, pair, device, check_only=False):
    config = verify_launch(launch)
    output = launch / ('merge_gate' if check_only else 'merges') / f'seed_{pair}'
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(config['training']['threads'])
    seed_everything(0)
    native, sources, cal, validation, indices, source_records = r.inputs(config, launch / 'sources', Path('data'), device, pair)
    output.mkdir(parents=True)
    if check_only:
        validation = make_loader(Subset(validation.dataset, range(32)), config['training'], device, 0)
    write_json(output / 'protocol.json', dict(config=config, replicate=pair, sources=source_records,
        calibration_indices=indices, methods=list(METHODS), group=GROUP, evaluation_split='validation',
        test_evaluated=False, check_only=check_only, shared_blocks=[6], labels_used_for_matching=False,
        source_training=False, gradient_fitting=False, normalization='frozen partition affine initialization; train-only BN reset over all eight actions',
        automatic_duplicate_policy='diagnostic only; exact oracle/export/reload/symmetry gates are mandatory'))
    images = next(iter(cal))[0][:config['merging']['probe_examples']].to(device)
    rows = evaluate_methods(config, native, sources, cal, validation, images, output,
        min(128, config['merging']['calibration_examples']) if check_only else config['merging']['calibration_examples'],
        min(128, config['merging']['recalibration_examples']) if check_only else config['merging']['recalibration_examples'])
    write_json(output / 'complete.json', dict(all_passed=True, rows=len(rows), check_only=check_only,
        replicate=pair, test_evaluated=False, prediction_accuracies_verified=True))


def summarize(launch):
    config = verify_launch(launch)
    rows, hashes = [], set()
    reference_indices = None
    for pair in config['training']['seeds']:
        directory = launch / 'merges' / f'seed_{pair}'
        complete = json.loads((directory / 'complete.json').read_text())
        protocol = json.loads((directory / 'protocol.json').read_text())
        if not complete['all_passed'] or complete['check_only'] or protocol['config'] != config:
            raise AssertionError('Incomplete or mismatched cohort')
        if reference_indices is None:
            reference_indices = protocol['calibration_indices']
        if protocol['calibration_indices'] != reference_indices:
            raise AssertionError('Different calibration cohorts')
        for source in protocol['sources']:
            if checkpoint_sha256(Path(source['checkpoint'])) != source['sha256'] or source['sha256'] in hashes:
                raise AssertionError('Changed or reused source checkpoint')
            hashes.add(source['sha256'])
        local = json.loads((directory / 'results.json').read_text())
        if [row['method'] for row in local] != list(METHODS):
            raise AssertionError('Missing or duplicated methods')
        for row in local:
            verify_predictions(row, torch.load(directory / f'{row["method"]}_predictions.pt', weights_only=True))
            rows.append(dict(row, replicate=pair))
    output = launch / 'summary'
    output.mkdir(exist_ok=False)
    groups = []
    lines = ['# D4 canonical regular full-backbone confirmation', '',
        'Validation only; five independent source pairs, fixed CIFAR-10 split; mean ± sample SD.', '',
        '| Method | Task mean (%) | Joint (%) |', '|---|---:|---:|']
    for method in METHODS:
        selected = [row for row in rows if row['method'] == method]
        stats = {metric: dict(mean=statistics.mean([100*r[metric] for r in selected]),
            std=statistics.stdev([100*r[metric] for r in selected])) for metric in ('mean_task_accuracy', 'joint_accuracy')}
        groups.append(dict(method=method, **stats))
        a,b=stats['mean_task_accuracy'],stats['joint_accuracy']
        lines.append(f'| {method} | {a["mean"]:.2f} ± {a["std"]:.2f} | {b["mean"]:.2f} ± {b["std"]:.2f} |')
    deltas = []
    for control in ('regular_equal', 'official_scalar', 'scalar_fit_full', 'ward_fit_full'):
        for metric in ('mean_task_accuracy', 'joint_accuracy'):
            differences = [100*(next(r[metric] for r in rows if r['replicate']==p and r['method']=='regular_full')
                - next(r[metric] for r in rows if r['replicate']==p and r['method']==control)) for p in config['training']['seeds']]
            deltas.append(dict(control=control, metric=metric, paired_differences_pp=differences,
                mean_pp=statistics.mean(differences), std_pp=statistics.stdev(differences)))
    write_json(output / 'summary.json', dict(rows=rows, groups=groups, paired_deltas=deltas,
        source_hashes_verified=len(hashes), prediction_rows_verified=len(rows), test_evaluated=False))
    (output / 'report.md').write_text('\n'.join(lines)+'\n')
    write_json(output / 'complete.json', dict(all_passed=True, rows=len(rows), source_hashes_verified=len(hashes), test_evaluated=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('synthetic-gate', 'merge', 'merge-gate', 'summary', 'verify'))
    parser.add_argument('--launch', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pair', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == 'synthetic-gate':
        synthetic_gate(args.output, torch.device(args.device))
    elif args.command == 'summary':
        summarize(args.launch)
    elif args.command == 'verify':
        verify_launch(args.launch)
    else:
        run(args.launch, args.pair, torch.device(args.device), args.command == 'merge-gate')


if __name__ == '__main__':
    main()
