"""Reproducible parameter-matched CIFAR campaign; all stages are independently restartable.

Primary accuracy is on identity views. Group-averaged accuracy and symmetry errors
are separate diagnostics. No CIFAR test data is read by this campaign.
"""
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from training.engine import classification_optimizer, epoch_learning_rate, train_epoch
from common.runtime import inference_flops, seed_everything, write_json
from merging.planar import residual_merging as r
from training.planar.data import training_data
from training.planar.disjoint_tasks import task_datasets, evaluate_task
from training.planar.data import augmentation_for_group
from training.planar.residual import build_residual_model
from training.planar.runtime import symmetry_actions
from merging.planar.zipit import recalibrate_batch_norm

METHODS = ['official_scalar', 'scalar_fit_full', 'regular_equal', 'regular_full']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(config):
    return build_residual_model(config['architecture'], group=config['cohort'])[0]


def loader(dataset, config, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=shuffle,
                      generator=generator, num_workers=4, pin_memory=True)


def datasets(config, augment=False):
    return task_datasets(Path('data'), config['training'], augment=augment)


def calibration(config):
    train, val, split = training_data(Path('data'), config['training'])
    gen = torch.Generator().manual_seed(config['training']['split_seed'] + 271828)
    labels, selections = train.dataset.targets, []
    for task in (0, 1):
        ids = [i for i in split['train'] if int(labels[i]) // 5 == task]
        order = torch.randperm(len(ids), generator=gen)[:2048]
        selections.append([ids[i] for i in order])
    ids = [i for pair in zip(*selections) for i in pair]
    assert not set(ids) & set(split['validation'])
    return loader(Subset(train.dataset, ids), config), loader(val, config), ids, split


def checkpoint(path, model, config, **extra):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    temporary = path.with_suffix('.tmp')
    torch.save(dict(state_dict=state, config=config, **extra), temporary)
    temporary.replace(path)


def train(root, config, index):
    pair, task = index // 2, 'ab'[index % 2]
    seed = pair + (10000 if task == 'b' else 0)
    output = root / 'sources' / f'pair_{pair}' / task
    if (output / 'complete.json').exists():
        return
    assert json.loads((root / 'gate/complete.json').read_text())['passed']
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    tr, val, split = datasets(config, augment=True)
    write_json(output / 'split_indices.json', split)
    sampler = torch.Generator().manual_seed(seed + 1)
    aug = torch.Generator().manual_seed(seed + 2)
    training, validation = loader(tr[task], config, True, sampler), loader(val[task], config)
    model = native(config).cuda()
    optimizer = classification_optimizer(model, config['training'])
    epochs = config['training']['epochs']
    history, best, start_epoch = [], float('inf'), 1
    last = output / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        assert saved['config'] == config
        model.load_state_dict(saved['state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value): state[key] = value.cuda()
        history, best, start_epoch = saved['history'], saved['best'], saved['epoch'] + 1
        torch.set_rng_state(saved['rng']); torch.cuda.set_rng_state_all(saved['cuda_rng'])
        sampler.set_state(saved['sampler_rng']); aug.set_state(saved['aug_rng'])
        random.setstate(saved['python_rng'])
    for epoch in range(start_epoch, epochs + 1):
        started = time.monotonic()
        rate = epoch_learning_rate(optimizer, config['training'], epoch)
        metrics = train_epoch(model, training, optimizer, 'cuda', augmentation_for_group('C4'), aug)
        validation_metrics = evaluate_task(model, validation, 'cuda', symmetry_actions('C4')[:1])
        torch.cuda.synchronize()
        history.append(dict(epoch=epoch, seconds=time.monotonic()-started, learning_rate=rate,
                            train=metrics, validation=validation_metrics))
        if validation_metrics['cross_entropy'] < best:
            best = validation_metrics['cross_entropy']
            checkpoint(output / 'best.pt', model, config, epoch=epoch, task=task, pair=pair)
        checkpoint(last, model, config, epoch=epoch, optimizer=optimizer.state_dict(), history=history, best=best,
                   rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                   sampler_rng=sampler.get_state(), aug_rng=aug.get_state(), python_rng=random.getstate())
        write_json(output / 'history.json', history)
        print(f'{config["cohort"]} pair={pair} task={task} epoch={epoch}/{epochs} '
              f'acc={validation_metrics["accuracy"]:.4f} seconds={history[-1]["seconds"]:.1f}', flush=True)
    model.load_state_dict(torch.load(output / 'best.pt', map_location='cpu', weights_only=True)['state_dict'], strict=True)
    repeated = evaluate_task(model, validation, 'cuda', symmetry_actions('C4')[:1])
    assert abs(repeated['cross_entropy'] - best) < 1e-6
    write_json(output / 'complete.json', dict(passed=True, epochs=epochs, best_validation_ce=best,
                config_sha256=digest(root / 'config.json'), strict_reload=True, test_evaluated=False))
    return history[0]['seconds']


class DiagonalMap(nn.Module):
    def __init__(self, diagonal):
        super().__init__(); self.register_buffer('diagonal', diagonal.detach().clone())
    def forward(self, x):
        return x * self.diagonal[None, :, None, None]


def optimize_shortcuts(model):
    """Remove numerical off-diagonal roundoff only in tied identity shortcuts.

    Per-model output equivalence is checked before saving/evaluating. Nontrivial
    diagonal factors (including the official epsilon normalization) are retained.
    """
    report = []
    for name, module in list(model.named_modules()):
        if not name.endswith('shortcut') or type(module) is not r.ChannelMap:
            continue
        a = module.matrix
        if a.shape[0] != a.shape[1]: continue
        off = a - a.diag().diag()
        error = float(off.abs().max())
        if error > 2e-6: continue
        parent_name, _, key = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, key, DiagonalMap(a.diag()))
        report.append(dict(site=name, off_diagonal_max=error))
    return report


def make_model(config, sources, variants, actions, method, depth):
    structured = method.startswith('regular')
    anchor = variants['regular_equal' if structured else 'official_scalar']
    cls = r.ResidualBackboneMerge if depth == 9 else r.ResidualStagePrefixMerge
    args = [sources, variants[method]] + ([] if depth == 9 else [depth])
    return cls(*args, actions=actions if structured else None, normalization_maps=anchor).cuda()


@torch.inference_mode()
def hidden(model, images, group, actions=None):
    """Probe every shared residual output; scalar actions are diagnostics only."""
    sites = [('stem', model.stem if hasattr(model, 'stem') else model.conv, 0)]
    sites += [(f'block{i+1}', block, i//3) for i, block in enumerate(model.blocks)]
    if hasattr(model, 'final_relu'): sites.append(('final_relu', model.final_relu, 2))
    values, handles = {}, []
    for name, module, stage in sites:
        handles.append(module.register_forward_hook(lambda m, x, y, name=name: values.__setitem__(name, y.detach().clone())))
    try:
        model(images); ref = dict(values); rows = []
        for g, (_, transform) in enumerate(symmetry_actions(group)):
            model(transform(images))
            for name, _, stage in sites:
                rho = actions[stage][g] if actions is not None else r.regular_actions(ref[name].shape[1], group)[g]
                expected = torch.einsum('ij,bjhw->bihw', rho.to(images), transform(ref[name]))
                rows.append(dict(site=name, element=g, relative_rms=float((values[name]-expected).norm()/expected.norm().clamp_min(1e-12))))
        return dict(relative_rms=max(row['relative_rms'] for row in rows), rows=rows,
                    scope='shared stem, every shared residual output, and shared final activation',
                    guaranteed=actions is not None)
    finally:
        for handle in handles: handle.remove()


@torch.inference_mode()
def evaluate(model, validation, group):
    metrics, predictions = r.study.evaluate(model, validation, 'cuda', group_name=group)
    z, y = predictions['logits'][:, 0], predictions['labels']
    p = torch.cat([z[:, :5].softmax(-1), z[:, 5:].softmax(-1)], -1)
    identity = dict(joint_accuracy=(p.argmax(-1)==y).double().mean().item())
    for t, name in enumerate(('a', 'b')):
        mask = y//5 == t
        identity[f'task_{name}_accuracy'] = (z[mask, t*5:(t+1)*5].argmax(-1)==y[mask]%5).double().mean().item()
    identity['mean_task_accuracy'] = (identity['task_a_accuracy'] + identity['task_b_accuracy'])/2
    return dict(**identity, mean_invariance_error=metrics['mean_invariance_error'],
                group_averaged=metrics, primary_views='identity', diagnostic_group=group), predictions


def load_sources(root, config, pair):
    sources, originals, hashes = [], [], {}
    for task in ('a', 'b'):
        path = root / 'sources' / f'pair_{pair}' / task / 'best.pt'
        complete = json.loads((path.parent / 'complete.json').read_text()); assert complete['passed']
        payload = torch.load(path, map_location='cpu', weights_only=True)
        assert payload['config'] == config
        model = native(config).cuda(); model.load_state_dict(payload['state_dict'], strict=True); model.eval()
        originals.append(model)
        sources.append(r.TensorResidual(model).cuda().eval())
        hashes[task] = digest(path)
    return originals, sources, hashes


def campaign_maps(records, settings, group):
    from merging.planar.regular_ward import regular_orbit_ward
    variants={name:[] for name in METHODS}; actions=[]
    for record in records:
        scalar=r.study.make_maps([record], 'official_scalar', settings['alpha'], settings['beta'], group_name=group)[0]
        equal=r.canonical_regular_map(regular_orbit_ward(r.study.similarities(record,group)[0],len(record['sum'])//2,group),group)
        fitted=r.fit_equivariant_decoder(record,equal,group,1.,settings['relative_ridge'])
        action=r.quotient_actions(equal.unmerge,group)
        for mapping in (equal,fitted):
            r.dense_map_checks(mapping.merge,mapping.unmerge,action,group)
            mapping.metadata['regular_audit']=r.regular_map_audit(mapping,group)
        variants['official_scalar'].append(scalar)
        variants['scalar_fit_full'].extend(r.fit_scalar_maps([record],[scalar],settings['relative_ridge'],group_name=group))
        variants['regular_equal'].append(equal);variants['regular_full'].append(fitted);actions.append(action)
    return variants,actions


def maps(root, config, pair, *, calibration_views='original'):
    if calibration_views not in ('all', 'original'):
        raise ValueError(f'Unsupported calibration views: {calibration_views}')
    assert json.loads((root/'merge_gate/complete.json').read_text())['passed']
    output = root / 'maps' / f'pair_{pair}'
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if previous.get('calibration_views', 'all') != calibration_views:
            raise ValueError('Cached CIFAR-10 maps use different calibration views')
    elif (output/'moments.pt').exists() or any(output.glob('interface_*.pt')):
        raise ValueError('Existing CIFAR-10 calibration artifacts have no protocol')
    if (output/'complete.json').exists():
        return
    originals, sources, hashes = load_sources(root, config, pair)
    cal, val, ids, split = calibration(config)
    images = next(iter(cal))[0][:2].cuda()
    checks = r.backbone_checks(originals, sources, images)
    write_json(output / 'structural_checks.json', checks)
    settings = config['merging']
    fitting_count = settings['calibration_examples']
    write_json(protocol_path, dict(config=config, sources=hashes, calibration_indices=ids,
               fitting_indices=ids[:fitting_count], split=split, test_evaluated=False,
               calibration_views=calibration_views))
    records_path = output / 'moments.pt'
    if records_path.exists():
        records = torch.load(records_path, weights_only=True)
    else:
        records = r.collect_backbone_statistics(
            sources, cal, 'cuda', fitting_count, settings['samples_per_batch'],
            location=settings['stream_matching_location'], rotations=calibration_views == 'all')
        torch.save(records, records_path)
    variants = {name: [] for name in METHODS}; actions = []
    for i, record in enumerate(records):
        path = output / f'interface_{i}.pt'
        if path.exists(): result = torch.load(path, weights_only=False)
        else:
            print(f'matching interface {i+1}/{len(records)} width={len(record["sum"])}', flush=True)
            v, a = campaign_maps([record], config['merging'], config['cohort'])
            result = dict(variants=v, actions=a); torch.save(result, path)
        for name in METHODS: variants[name].extend(result['variants'][name])
        actions.extend(result['actions'])
    payload = dict(variants=variants, actions=actions)
    # Internal artifacts contain ZipMap dataclasses; never load untrusted inputs here.
    torch.save(payload, output / 'maps.pt')
    pair_model = r.study.SourcePair(sources).cuda().eval()
    group = config['cohort']
    metrics, predictions = evaluate(pair_model, val, group)
    torch.save(predictions, output / 'source_predictions.pt')
    source_hidden = [hidden(s,images,group,
        [r.regular_actions(s.blocks[i].conv2.out_channels,group) for i in (2,5,8)]) for s in sources]
    write_json(output / 'source_results.json', dict(**metrics, hidden_equivariance=source_hidden, flops=inference_flops(pair_model, images[:1])['total'],
        individual_flops=[inference_flops(s,images[:1])['total'] for s in sources],
        native_parameters=[sum(p.numel() for p in m.parameters()) for m in originals],
        exported_parameters=sum(p.numel() for p in pair_model.parameters())))
    write_json(output / 'complete.json', dict(passed=True, source_sha256=hashes, test_evaluated=False))


def gate(root, config):
    output = root / 'merge_gate'; output.mkdir(parents=True, exist_ok=True)
    if (output/'complete.json').exists(): return
    small = copy.deepcopy(config)
    small['architecture']['fields'] = [1, 2, 4]
    originals = [native(small).cuda().eval() for _ in range(2)]
    images = torch.randn(2, 3, 33, 33, device='cuda')
    sources = [r.TensorResidual(m).cuda().eval() for m in originals]
    write_json(output/'recovery.json', r.backbone_checks(originals, sources, images))
    controls = r.backbone_control_maps(sources[0], True)
    variants = {'regular_equal': controls}; actions = [r.quotient_actions(m.unmerge, config['cohort']) for m in controls]
    method = next(iter(variants))
    with torch.inference_mode():
        expected = torch.cat([s(images) for s in sources], 1)
        for depth in (3, 9):
            model = make_model(small,sources,variants,actions,method,depth).eval()
            torch.testing.assert_close(model(images),expected,atol=5e-5,rtol=5e-4)
            before = model(images).clone(); optimize_shortcuts(model)
            torch.testing.assert_close(model(images),before,atol=5e-5,rtol=5e-4)
            assert hidden(model,images,config['cohort'],actions)['relative_rms'] < 2e-5
    from torch.utils.data import TensorDataset
    calibration_probe = DataLoader(TensorDataset(torch.randn(16,3,33,33), torch.arange(16)%10), batch_size=8)
    records = r.collect_backbone_statistics(sources, calibration_probe, 'cuda', 16, 32)
    fitted_variants, assigned = campaign_maps(records, config['merging'], config['cohort'])
    for method in METHODS:
        for depth in (3,9):
            model = make_model(small,sources,fitted_variants,assigned,method,depth)
            recalibrate_batch_norm(model,calibration_probe,'cuda',16,
                input_actions=[a for _,a in symmetry_actions(config['cohort'])])
            model.eval()
            with torch.inference_mode(): before=model(images).clone()
            optimize_shortcuts(model)
            with torch.inference_mode(): torch.testing.assert_close(model(images),before,atol=5e-5,rtol=5e-4)
            rebuilt=make_model(small,sources,fitted_variants,assigned,method,depth)
            optimize_shortcuts(rebuilt);rebuilt.load_state_dict(model.state_dict(),strict=True);rebuilt.eval()
            with torch.inference_mode(): torch.testing.assert_close(rebuilt(images),model(images),atol=0,rtol=0)
            if method.startswith('regular'):
                assert hidden(model,images,config['cohort'],assigned)['relative_rms'] < 2e-5
            del rebuilt
    del originals, sources, model
    write_json(output/'complete.json', dict(passed=True, depths=[3, 9], test_evaluated=False))
