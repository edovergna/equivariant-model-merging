"""CIFAR validation under the standing finite-group baseline protocol."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import time

import torch
from torch import nn

from merging.baselines import (
    FULL_SHARING_ONLY, STANDING_PROTOCOL, depth_exclusion,
    REQUIRED, STRUCTURED, OperatorProjection, complete_rows, field_alignment, preflight, pulls,
)
from merging.reconstruction import reconstruction_error
from common.runtime import environment_info, inference_flops, inference_latency, seed_everything, write_json
from training import cifar10 as campaign
from merging.methods import selected_methods
from merging.planar import residual_merging as r
from common.finite_group import planar_group
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import ZipMap, recalibrate_batch_norm

METHODS = (*REQUIRED, 'zipit_fit', 'zipit_fit_project')
ARCHIVED = dict(zipit='official_scalar', zipit_fit='scalar_fit_full',
                equizipit='regular_equal', equizipit_fit='regular_full')


def read(path):
    return json.loads(path.read_text())


def average_maps(records, group, aligned):
    result = []
    for record in records:
        width = len(record['sum']) // 2
        identity = torch.eye(width)
        permutation = identity
        info = {}
        if aligned:
            correlation = r.study.similarities(record, group.name)[0][:width, width:]
            indices, info = field_alignment(correlation, group)
            permutation = identity[indices]
        m = torch.cat((identity, permutation), 1) / 2
        result.append(ZipMap(m, 2 * m.T, info))
    return result


@torch.no_grad()
def projected(model, projection):
    """Clone an unconstrained residual model and project its executed graph."""
    result = copy.deepcopy(model)
    group = projection.group

    def layer(module, inp=True, out=True):
        module.weight.copy_(projection.operator(module.weight, input_regular=inp, output_regular=out))
        bias = projection.bias(module.bias, regular=out)
        if bias is not None:
            module.bias.copy_(bias)

    def norm(module):
        # Tie learned affine parameters. Running moments are reset from data next.
        return r.orbit_norm(module, group.name)

    def shortcut(module):
        if isinstance(module, nn.Conv2d):
            layer(module)
        elif type(module) is r.ChannelMap:
            module.matrix.copy_(projection.operator(module.matrix, input_regular=True, output_regular=True))
        elif isinstance(module, campaign.DiagonalMap):
            module.diagonal.copy_(projection.bias(module.diagonal, regular=True))
        elif not isinstance(module, nn.Identity):
            raise ValueError(f'Unsupported shortcut {type(module)}')

    layer(result.stem, inp=False)
    for block in result.blocks:
        layer(block.conv1)
        layer(block.conv2)
        block.bn1 = norm(block.bn1)
        block.bn2 = norm(block.bn2)
        shortcut(block.shortcut)
    if hasattr(result, 'suffixes'):
        for tail in result.suffixes:
            shortcut(tail.decoder)
    else:
        result.final_bn = norm(result.final_bn)
        for head in result.heads:
            layer(head, out=False)
    return result


@torch.inference_mode()
def hidden(model, images, group, spatial):
    """Probe stems, branch features, stream outputs, and retained suffixes."""
    captures, handles = {}, []
    for name, module in model.named_modules():
        key = name.rsplit('.', 1)[-1]
        if key in ('stem', 'conv1', 'conv2', 'decoder', 'final_relu') or (
                '.blocks.' in f'.{name}.' and key.isdigit() and len(name.split('.')) >= 2
                and name.split('.')[-2] == 'blocks'):
            handles.append(module.register_forward_hook(
                lambda _m, _x, value, name=name: captures.__setitem__(name, value.detach().clone())))
    try:
        model(images)
        reference = dict(captures)
        errors = {}
        for g, action in enumerate(spatial):
            model(action(images))
            for name, value in reference.items():
                expected = action(value).index_select(1, pulls(group, value.shape[1], value.device)[g])
                gap = (expected - captures[name]).norm() / expected.norm().clamp_min(1e-12)
                errors.setdefault(name, []).append(float(gap))
    finally:
        for handle in handles:
            handle.remove()
    return dict(by_site=errors, max_relative_rms=max(max(values) for values in errors.values()))


@torch.inference_mode()
def measure(model, validation, probe, group, spatial, supported):
    metrics, predictions = r.study.evaluate(model, validation, 'cuda', supported=supported, group_name=group.name)
    z, labels = predictions['logits'], predictions['labels']
    task_scores = {}
    for task in supported:
        t = ('a', 'b').index(task)
        mask = labels // 5 == t
        correct = z[mask, :, 5*t:5*(t+1)].argmax(-1) == (labels[mask] % 5)[:, None]
        task_scores[task] = dict(examples=int(mask.sum()), accuracy=float(correct[:, 0].double().mean()),
                                 accuracy_by_action=correct.double().mean(0).tolist(),
                                 robust_accuracy=float(correct.all(1).double().mean()))
    joint = None
    if len(supported) == 2:
        probabilities = torch.cat((z[:, 0, :5].softmax(-1), z[:, 0, 5:].softmax(-1)), -1)
        joint = float((probabilities.argmax(1) == labels).double().mean())
    image = probe[:1]
    flops = inference_flops(model, image)['total']
    latency = inference_latency(model, image, warmup=5, iterations=10, rounds=3)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_memory = torch.cuda.memory_allocated()
    model(image)
    torch.cuda.synchronize()
    resources = dict(flops=flops, flop_convention='2 FLOPs per MAC; executed convolution/matmul',
                     parameters=sum(p.numel() for p in model.parameters()),
                     state_bytes=sum(v.numel() * v.element_size() for v in model.state_dict().values()),
                     latency=latency, forward_peak_allocated_increment=torch.cuda.max_memory_allocated()-start_memory)
    return dict(task_aware=task_scores, mean_task_accuracy=sum(x['accuracy'] for x in task_scores.values())/len(task_scores),
                joint_accuracy=joint, joint_rule='historical within-head softmax heuristic; auxiliary only',
                probability_invariance_mse=metrics['mean_invariance_error'],
                hidden_equivariance=hidden(model, probe, group, spatial), resources=resources), predictions


def local_diagnostics(maps, moments, depth, order):
    stages = (depth - 1) // 3 + 1
    output = {}
    for i in (*range(stages), *range(3, 3 + depth)):
        record, m = moments[i], maps[i]
        output[str(i)] = dict(m.metadata, target_channels=len(m.merge), target_fields=len(m.merge)//order,
                              raw_reconstruction_error=reconstruction_error(
                                  record['product'].double()/record['count'], m.merge.double(), m.unmerge.double()))
    return output


def run(source_root, output, pair, depth, requested=None):
    preflight(METHODS)
    methods = selected_methods(requested)
    config = read(source_root/'config.json')
    if config['cohort'] not in ('C4', 'D4') or depth not in config['merging']['shared_blocks']:
        raise ValueError('Expected a frozen C4 or D4 campaign and a configured depth')
    if pair not in config['training']['seeds']:
        raise ValueError('Expected a frozen source pair')
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and read(protocol_path)['protocol'] != STANDING_PROTOCOL:
        raise ValueError('Choose a new output directory for the current standing protocol')
    group = planar_group(config['cohort'])
    transformations = symmetry_actions(group.name)
    spatial = tuple(fn for _, fn in transformations)
    projection = OperatorProjection(group, spatial)
    map_root = source_root/'maps'/f'pair_{pair}'
    protocol = read(map_root/'protocol.json')
    calibration_views = protocol.get('calibration_views', 'all')
    if calibration_views not in ('all', 'original'):
        raise ValueError(f'Unsupported calibration views: {calibration_views}')
    normalization_actions = spatial if calibration_views == 'all' else spatial[:1]
    originals, sources, hashes = campaign.load_sources(source_root, config, pair)
    del originals
    cal, val, ids, split = campaign.calibration(config)
    if hashes != protocol['sources'] or ids != protocol['calibration_indices'] or split != protocol['split']:
        raise ValueError('Cached calibration artifacts differ from the frozen source protocol')
    moments = torch.load(map_root/'moments.pt', weights_only=True)
    saved = torch.load(map_root/'maps.pt', weights_only=False, map_location='cpu')
    variants, actions = saved['variants'], saved['actions']
    images, _ = next(iter(cal))
    probe = images[:16].cuda()
    legacy = source_root/'merges'/f'pair_{pair}'/f'blocks_{depth}'
    launch_protocol = dict(
        protocol=STANDING_PROTOCOL, methods=list(methods), pair=pair, group=group.name, source_seeds=[pair, 10000+pair],
        source_sha256=hashes, split=split, config=config, shared_blocks=depth, width_ratio=1,
        maps_sha256=campaign.digest(map_root/'maps.pt'), moments_sha256=campaign.digest(map_root/'moments.pt'),
        calibration_ids=ids[:1024], normalization_ids=ids, probe_ids=ids[:16], group_actions=[k for k, _ in transformations],
        action=f'canonical left regular channels with the archived {group.name} spatial convention',
        projection='existing ZipIt order; full spatial/channel Reynolds average, then orbit BN recalibration',
        alignment='signed Pearson over all aligned orientations; zero variance floors as in archived statistics; first phase on ties; SciPy deterministic assignment',
        normalization=('anchor affine values or orbit mean of scalar affine values; '
                       f'training-only cumulative BN, 4096 examples and {len(normalization_actions)} views'),
        calibration_views=calibration_views,
        primary='identity-view macro task-aware accuracy', environment=environment_info(torch.device('cuda')),
        accelerator=torch.cuda.get_device_name(), precision='FP32, TF32 disabled', test_evaluated=False)
    if calibration_views == 'all':
        launch_protocol['normalization'] = launch_protocol['normalization'].replace(
            f'{group.order} views', f'{group.order} {group.name} views')
    if protocol_path.exists():
        previous_protocol = read(protocol_path)
        previous_protocol.setdefault('calibration_views', 'all')
        if previous_protocol != launch_protocol:
            raise ValueError('Existing output has a different evaluation protocol')
    write_json(protocol_path, launch_protocol)
    rows = []
    for method in methods:
        path = output/f'{method}.json'
        if reason := depth_exclusion(method, depth, len(sources[0].blocks)):
            row = dict(method=method, status='not_applicable', reason=reason, pair=pair,
                       shared_blocks=depth, split='validation', source_sha256=hashes, test_evaluated=False)
            write_json(path, row)
            rows.append(row)
            continue
        if path.exists() and (previous := read(path))['status'] == 'complete':
            rows.append(previous)
            continue
        start = time.perf_counter()
        diagnostics, predecessor, checkpoint = None, None, None
        supported = ('a', 'b')
        try:
            if method in ('source_a', 'source_b'):
                task = method[-1]
                model = r.study.TaskSource(sources['ab'.index(task)], task)
                supported = (task,)
            elif method == 'ensemble':
                model = r.study.SourcePair(sources)
            elif calibration_views == 'all' and method in ARCHIVED and (legacy/f'{ARCHIVED[method]}.json').exists():
                key = ARCHIVED[method]
                archived = legacy/f'{key}.pt'
                model = campaign.make_model(config, sources, variants, actions, key, depth)
                campaign.optimize_shortcuts(model)
                archived_row = read(legacy/f'{key}.json')
                state = torch.load(archived, weights_only=True, map_location='cpu')
                if (archived_row['source_sha256'] != hashes or archived_row['pair'] != pair
                        or archived_row['test_evaluated'] or state['config'] != config
                        or state['shared_blocks'] != depth or state['method'] != key):
                    raise ValueError('Archived merge differs from the frozen pair and method')
                model.load_state_dict(state['state_dict'], strict=True)
                checkpoint = output/f'{method}.pt'
                shutil.copyfile(archived, checkpoint)
                if campaign.digest(checkpoint) != campaign.digest(archived):
                    raise AssertionError('Archived checkpoint copy differs')
                diagnostics = local_diagnostics(variants[key], moments, depth, group.order)
            else:
                if method in FULL_SHARING_ONLY:
                    maps = average_maps(moments, group, method == 'equiv_align_avg')
                    model = r.ResidualBackboneMerge(sources, maps, actions=actions).cuda()
                    diagnostics = local_diagnostics(maps, moments, depth, group.order)
                elif method in ARCHIVED:
                    key = ARCHIVED[method]
                    model = campaign.make_model(config, sources, variants, actions, key, depth)
                    diagnostics = local_diagnostics(variants[key], moments, depth, group.order)
                else:
                    parent = 'zipit' if method == 'zipit_project' else 'zipit_fit'
                    source_file = output/f'{parent}.pt'
                    sha = campaign.digest(source_file)
                    if read(output/f'{parent}.json')['checkpoint_sha256'] != sha:
                        raise AssertionError('Projection predecessor does not match the exact ZipIt row')
                    predecessor = dict(method=parent, checkpoint_sha256=sha)
                    key = ARCHIVED[parent]
                    model = campaign.make_model(config, sources, variants, actions, key, depth)
                    campaign.optimize_shortcuts(model)
                    model.load_state_dict(torch.load(source_file, weights_only=True, map_location='cpu')['state_dict'], strict=True)
                    model = projected(model, projection)
                with torch.inference_mode():
                    recalibrate_batch_norm(model, cal, 'cuda', 4096, input_actions=normalization_actions)
                model.eval()
                campaign.optimize_shortcuts(model)
                checkpoint = output/f'{method}.pt'
                campaign.checkpoint(checkpoint, model, config, method=method, shared_blocks=depth,
                                    predecessor=predecessor)
                with torch.inference_mode():
                    expected = model(probe[:2])
                    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict'], strict=True)
                    torch.testing.assert_close(model(probe[:2]), expected, atol=0, rtol=0)
            torch.cuda.synchronize()
            setup_time = time.perf_counter() - start
            result, predictions = measure(model.eval(), val, probe, group, spatial, supported)
            if method in STRUCTURED:
                if result['hidden_equivariance']['max_relative_rms'] >= 2e-5 or result['probability_invariance_mse'] >= 1e-8:
                    raise AssertionError(f'Failed full-network symmetry gate: {result["hidden_equivariance"]}')
            prediction_path = output/f'{method}_predictions.pt'
            torch.save(predictions, prediction_path)
            row = dict(method=method, status='complete', pair=pair, shared_blocks=depth, **result,
                       source_sha256=hashes, setup_seconds=setup_time, local_map_diagnostics=diagnostics,
                       checkpoint_sha256=campaign.digest(checkpoint) if checkpoint else None,
                       prediction_sha256=campaign.digest(prediction_path), predecessor=predecessor,
                       split='validation', test_evaluated=False)
        except Exception as error:
            row = dict(method=method, status='failed', reason=f'{type(error).__name__}: {error}',
                       pair=pair, shared_blocks=depth, split='validation', test_evaluated=False)
        write_json(path, row)
        rows.append(row)
        print(method, row.get('mean_task_accuracy', row.get('reason')), flush=True)
    passed = complete_rows(rows, methods)
    write_json(output/'results.json', rows)
    write_json(output/'complete.json', dict(passed=passed, split='validation', rows=len(rows), test_evaluated=False))
    if not passed:
        raise RuntimeError('Standing evaluation contains failed rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/paper_cifar_20261124/C4'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pair', type=int, default=0)
    parser.add_argument('--depth', type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.source, args.output, args.pair, args.depth)
