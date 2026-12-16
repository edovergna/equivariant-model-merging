"""Score frozen CIFAR-10 and PathMNIST standing baselines on official test data."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

GROUPS = ('C4', 'D4')
DEPTHS = (3, 9)
PAIR_COUNTS = {'cifar10': 5, 'pathmnist': 5}
LABELS = {
    'source_a': 'Source A', 'source_b': 'Source B', 'ensemble': 'Unmerged pair',
    'zipit': 'ZipIt', 'weight_avg': 'Weight averaging',
    'equiv_align_avg': 'Equivariant alignment + averaging',
    'zipit_project': 'ZipIt + projection', 'equizipit': 'EquiZipIt',
    'equizipit_fit': 'EquiZipIt + fit', 'zipit_fit': 'ZipIt + fit',
    'zipit_fit_project': 'ZipIt + fit + projection',
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def evaluate(dataset, group_name, pair, source, standing, output, transform_seed=None,
             direct_paths=False, selected_depth=None, all_actions=False, methods=None):
    if all_actions and transform_seed is not None:
        raise ValueError('Choose random transforms or exhaustively score all actions')

    import numpy as np
    import torch

    from merging.baselines import OperatorProjection, depth_exclusion
    from common.runtime import artifact_path, seed_everything
    from evaluation.protocol import accuracy_metrics, all_action_accuracy_metrics, transform_batches
    from training import cifar10 as campaign
    from merging import cifar10 as cifar
    from training import pathmnist as pathdata
    from merging import pathmnist as pathstanding
    from merging.planar import residual_merging as residual
    from training.planar.data import image_dataset
    from common.finite_group import planar_group
    from training.planar.runtime import symmetry_actions

    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    group = planar_group(group_name)
    action_names, spatial = zip(*symmetry_actions(group_name))
    projection = OperatorProjection(group, spatial)
    is_cifar = dataset == 'cifar10'
    source, standing = artifact_path(source), artifact_path(standing)
    if is_cifar:
        if not direct_paths:
            source = source / group_name
            standing = standing / group_name / f'pair_{pair}'
        config = read(source / 'config.json')
        reference_depth = selected_depth or DEPTHS[0]
        protocol = read(standing / f'blocks_{reference_depth}' / 'protocol.json')
        originals, sources, hashes = campaign.load_sources(source, config, pair)
        del originals
        maps_dir = source / 'maps' / f'pair_{pair}'
        maps_path = maps_dir / 'maps.pt'
        moments_path = maps_dir / 'moments.pt'
        if digest(moments_path) != protocol['moments_sha256']:
            raise ValueError('CIFAR-10 frozen calibration moments differ')
        moments = torch.load(moments_path, weights_only=True, map_location='cpu')
        partition = {'a': list(range(5)), 'b': list(range(5, 10))}
        valid = image_dataset(Path('data'), True, dataset='cifar10')
        validation_samples = [valid[i] for i in protocol['split']['validation'][:16]]
        test = image_dataset(Path('data'), False, dataset='cifar10')
        if torch.bincount(test.targets).tolist() != [1000] * 10:
            raise ValueError('Unexpected CIFAR-10 test class counts')
        loader = campaign.loader(test, config)
    else:
        standing = standing / group_name
        protocol = read(standing / 'protocol.json')
        source_protocol_path = source / 'protocol.json'
        trained = read(source_protocol_path)
        config = trained['config']
        partition = trained['class_partition']
        if (digest(source_protocol_path) != protocol['training_protocol_sha256']
                or partition != protocol['class_partition']):
            raise ValueError('PathMNIST training protocol differs from standing run')
        source_models, hashes, _ = pathstanding.load_sources(source, group_name, trained)
        sources = list(source_models.values())
        maps_path = standing / 'maps.pt'
        archive_path = Path('data/pathmnist/pathmnist.npz')
        if digest(archive_path) != protocol['archive_sha256']:
            raise ValueError('PathMNIST archive differs from standing run')
        with np.load(archive_path, allow_pickle=False) as archive:
            valid = pathdata.Specialist(*pathdata.official_split(archive, 'val'),
                                        list(range(9)), trained['normalization'])
            validation_samples = [valid[i] for i in range(16)]
            test = pathdata.Specialist(*pathdata.official_split(archive, 'test'),
                                       list(range(9)), trained['normalization'])
        loader = pathdata.batches(test, config['training'])

    if protocol['group'] != group_name or protocol['source_sha256'] != hashes:
        raise ValueError('Frozen weights differ from standing run')
    maps_hash = digest(maps_path)
    if is_cifar and maps_hash != protocol['maps_sha256']:
        raise ValueError('Frozen CIFAR-10 maps differ')
    saved = torch.load(maps_path, weights_only=not is_cifar, map_location='cpu')
    variants, actions = saved['variants'], saved['actions']
    if not is_cifar:
        variants = {name: [residual.ZipMap(**m) for m in maps] for name, maps in variants.items()}

    # Cache only decoded test inputs. Evaluation retains the original batch size.
    batches = [(x.cuda(), y) for x, y in loader]
    labels = torch.cat([y for _, y in batches])
    if len(labels) != len(test):
        raise ValueError('Incomplete test loader')
    transformed, transform_ids = (None, None)
    if transform_seed is not None:
        transformed, transform_ids = transform_batches(batches, spatial, transform_seed)
    probe = batches[0][0][:16]
    validation_images = torch.stack([x for x, _ in validation_samples]).cuda()
    validation_labels = torch.tensor([y for _, y in validation_samples])

    def build(method, depth):
        if method in cifar.FULL_SHARING_ONLY:
            maps = cifar.average_maps(moments, group, method == 'equiv_align_avg') if is_cifar else variants[method]
            model = residual.ResidualBackboneMerge(sources, maps, actions=actions).cuda()
        else:
            parent = pathstanding.PARENTS.get(method, method)
            model = campaign.make_model(dict(cohort=group_name), sources, variants, actions,
                                        cifar.ARCHIVED[parent], depth)
            campaign.optimize_shortcuts(model)
            if parent != method:
                model = cifar.projected(model, projection)
        campaign.optimize_shortcuts(model)
        return model

    for depth in (DEPTHS if selected_depth is None else (selected_depth,)):
        case = standing / f'blocks_{depth}'
        target = output / dataset / group_name / f'pair_{pair}' / f'blocks_{depth}'
        target.mkdir(parents=True, exist_ok=True)
        reference = read(case / 'results.json')
        if (not read(case / 'complete.json')['passed']
                or [row['method'] for row in reference] != list(cifar.METHODS)):
            raise ValueError(f'Incomplete or mismatched validation run {case}')
        if is_cifar:
            depth_protocol = read(case / 'protocol.json')
            if any(depth_protocol[key] != protocol[key] for key in
                   ('source_sha256', 'maps_sha256', 'moments_sha256', 'split', 'pair', 'config')):
                raise ValueError(f'Validation metadata differs at depth {depth}')
        rows = []
        for baseline in reference:
            method = baseline['method']
            if methods is not None and method not in methods:
                continue
            row = dict(method=method, dataset=dataset, group=group_name, pair=pair,
                       shared_blocks=depth, split='test', test_evaluated=True, source_sha256=hashes,
                       transform_seed=transform_seed)
            if all_actions:
                row['all_actions'] = True
            if baseline['test_evaluated'] or baseline['source_sha256'] != hashes:
                raise ValueError(f'Unexpected validation reference {case}/{method}')
            if not is_cifar and baseline['maps_sha256'] != maps_hash:
                raise ValueError('PathMNIST validation maps differ')
            if reason := depth_exclusion(method, depth, len(sources[0].blocks)):
                # Early PathMNIST runs archived partial averaging scores. The
                # final validation table excludes those methods at this depth.
                allowed = ('not_applicable',) if is_cifar else ('not_applicable', 'complete')
                if baseline['status'] not in allowed:
                    raise ValueError(f'Unexpected validation eligibility for {method}')
                rows.append(dict(row, status='not_applicable', reason=reason))
                continue
            if baseline['status'] != 'complete':
                raise ValueError(f'Validation checkpoint unavailable {case}/{method}')
            result_path = target / f'{method}.json'
            if result_path.exists():
                previous = read(result_path)
                if (previous.get('transform_seed') != transform_seed
                        or previous.get('all_actions', False) != all_actions
                        or previous['checkpoint_sha256'] != baseline.get('checkpoint_sha256')
                        or previous['source_sha256'] != hashes
                        or previous['validation_prediction_sha256'] != baseline['prediction_sha256']
                        or previous['prediction_sha256'] != digest(target / f'{method}_predictions.pt')):
                    raise ValueError(f'Existing test output differs from reference for {method}')
                rows.append(previous)
                continue
            supported = ('a', 'b')
            checkpoint_hash = baseline.get('checkpoint_sha256')
            if method in ('source_a', 'source_b'):
                task = method[-1]
                supported = (task,)
                model = sources['ab'.index(task)]
                if is_cifar:
                    model = residual.study.TaskSource(model, task)
            elif method == 'ensemble':
                model = residual.study.SourcePair(sources)
            else:
                checkpoint = case / f'{method}.pt'
                if digest(checkpoint) != checkpoint_hash:
                    raise ValueError(f'Frozen checkpoint differs {checkpoint}')
                if predecessor := baseline.get('predecessor'):
                    parent = next(r for r in reference if r['method'] == predecessor['method'])
                    if parent['checkpoint_sha256'] != predecessor['checkpoint_sha256']:
                        raise ValueError(f'Projection predecessor differs {checkpoint}')
                model = build(method, depth)
                state = torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict']
                model.load_state_dict(state, strict=True)
                del state
            validation_path = case / f'{method}_predictions.pt'
            if digest(validation_path) != baseline['prediction_sha256']:
                raise ValueError(f'Validation reference predictions differ {validation_path}')
            cached = torch.load(validation_path, weights_only=True, map_location='cpu')
            expected = cached['logits'][:16, 0] if is_cifar else cached['logits'][:16]
            if not torch.equal(cached['labels'][:16], validation_labels):
                raise ValueError(f'Validation reference sample order differs {validation_path}')
            with torch.inference_mode():
                model.eval()
                restored = model(validation_images).cpu()
                torch.testing.assert_close(restored, expected, rtol=5e-4, atol=3e-4)
                logits = torch.cat([model(x).cpu() for x, _ in batches])
                probe_logits = [model(action(probe)).cpu() for action in spatial]
                rms = cifar.hidden(model, probe, group, spatial)['max_relative_rms']
                rotated_logits = (torch.cat([model(x).cpu() for x, _ in transformed])
                                  if transformed is not None else None)
                action_logits = None
                if all_actions:
                    action_logits = torch.stack([
                        logits,
                        *(torch.cat([model(action(x)).cpu() for x, _ in batches]) for action in spatial[1:]),
                    ])
            own_logits = logits.split([len(partition[t]) for t in (('a', 'b') if is_cifar else supported)], -1)
            if is_cifar and len(supported) == 1:
                own_logits = (own_logits['ab'.index(supported[0])],)
            task_aware = {}
            for task, own in zip(supported, own_logits):
                correct = pathstanding.task_accuracy(own, labels, partition[task])
                task_aware[task] = dict(accuracy=float(correct.double().mean()), examples=len(correct))
            classes = [partition[task] for task in supported]
            metrics = accuracy_metrics(own_logits, labels, classes)
            invariance = max(float((value - probe_logits[0]).abs().max()) for value in probe_logits)
            prediction_path = target / f'{method}_predictions.pt'
            predictions = dict(logits=logits, labels=labels, supported=list(supported))
            transformed_metrics = None
            if transform_seed is not None:
                widths = [len(partition[t]) for t in (('a', 'b') if is_cifar else supported)]
                rotated_heads = rotated_logits.split(widths, -1)
                if is_cifar and len(supported) == 1:
                    rotated_heads = (rotated_heads['ab'.index(supported[0])],)
                transformed_metrics = accuracy_metrics(rotated_heads, labels, classes)
                predictions.update(transformed_logits=rotated_logits, transform_ids=transform_ids)
            if all_actions:
                action_heads = action_logits.split(
                    [len(partition[t]) for t in (('a', 'b') if is_cifar else supported)], -1)
                if is_cifar and len(supported) == 1:
                    action_heads = (action_heads['ab'.index(supported[0])],)
                transformed_metrics = all_action_accuracy_metrics(action_heads, labels, classes, action_names)
                predictions.update(action_logits=action_logits, action_names=list(action_names))
            pathstanding.save(prediction_path, predictions)
            result = dict(row, status='complete', checkpoint_sha256=checkpoint_hash,
                          validation_prediction_sha256=baseline['prediction_sha256'],
                          validation_probe_max_abs=float((restored - expected).abs().max()),
                          prediction_sha256=digest(prediction_path), test_examples=len(labels),
                          task_aware=task_aware, **metrics, transformed=transformed_metrics,
                          validation_accuracy=baseline['mean_task_accuracy'],
                          flops=baseline['resources']['flops'],
                          test_probe_hidden_relative_rms=rms,
                          test_probe_logit_invariance_max_abs=invariance)
            write(result_path, result)
            rows.append(result)
            print(dataset, group_name, pair, depth, method, f"{100 * result['mean_task_accuracy']:.2f}", flush=True)
            del model
        write(target / 'results.json', rows)
        write(target / 'complete.json', dict(passed=True, rows=len(rows), test_evaluated=True))


def summarize(output, dataset, pairs=None):
    pair_count = PAIR_COUNTS[dataset] if pairs is None else pairs
    table = [f'# {dataset} standing baselines on the official test split', '',
             'Mean ± sample SD across training pairs. Accuracy is identity-view task-aware accuracy (%).',
             '', '| Method | C4 · 3 blocks | C4 · 9 blocks | D4 · 3 blocks | D4 · 9 blocks |',
             '|---|---:|---:|---:|---:|']
    inputs, conditions = {}, {}
    for group in GROUPS:
        for depth in DEPTHS:
            cases = []
            for pair in range(pair_count):
                root = output / dataset / group / f'pair_{pair}' / f'blocks_{depth}'
                gate = read(root / 'complete.json')
                path = root / 'results.json'
                rows = read(path)
                if not gate['passed'] or {r['method'] for r in rows} != set(LABELS):
                    raise ValueError(f'Incomplete test results in {root}')
                for row in rows:
                    if (row['dataset'], row['group'], row['pair'], row['shared_blocks'],
                            row['split'], row['test_evaluated']) != (dataset, group, pair, depth, 'test', True):
                        raise ValueError(f'Mismatched test provenance in {root}')
                cases.append({r['method']: r for r in rows})
                inputs[str(path.relative_to(output))] = digest(path)
            conditions[group, depth] = cases
    summary = []
    sections = []
    for method, label in LABELS.items():
        cells = []
        for (group, depth), cases in conditions.items():
            runs = [case[method] for case in cases]
            row = dict(method=method, group=group, shared_blocks=depth, split='test',
                       n=len(runs), status=runs[0]['status'])
            if any(r['status'] != row['status'] for r in runs):
                raise ValueError(f'Inconsistent test status for {method}')
            if row['status'] == 'complete':
                scores = [100 * r['mean_task_accuracy'] for r in runs]
                val = [100 * r['validation_accuracy'] for r in runs]
                row.update(mean_accuracy=mean(scores), sample_sd=stdev(scores),
                           validation_mean=mean(val), test_minus_validation_pp=mean(t-v for t,v in zip(scores,val)),
                           per_pair_accuracy=scores, flops=mean(r['flops'] for r in runs),
                           worst_test_probe_hidden_relative_rms=max(r['test_probe_hidden_relative_rms'] for r in runs))
                if runs[0]['joint_accuracy'] is not None:
                    joint = [100 * r['joint_accuracy'] for r in runs]
                    row.update(joint_accuracy=mean(joint), joint_sample_sd=stdev(joint))
                cells.append(f'{mean(scores):.2f} ± {stdev(scores):.2f}')
            else:
                cells.append('—')
            summary.append(row)
        table.append('| ' + ' | '.join([label, *cells]) + ' |')
    for group, depth in conditions:
        sections.extend(['', f'## {group}, {depth} shared blocks', '',
                         '| Method | Test accuracy (%) | Test − validation (pp) | GFLOPs | Test probe hidden relative RMS | Joint accuracy (%) |',
                         '|---|---:|---:|---:|---:|---:|'])
        for row in summary:
            if row['group'] != group or row['shared_blocks'] != depth or row['status'] != 'complete':
                continue
            joint = f"{row['joint_accuracy']:.2f} ± {row['joint_sample_sd']:.2f}" if 'joint_accuracy' in row else '—'
            sections.append(f"| {LABELS[row['method']]} | {row['mean_accuracy']:.2f} ± {row['sample_sd']:.2f} | "
                            f"{row['test_minus_validation_pp']:+.2f} | {row['flops']/1e9:.2f} | "
                            f"{row['worst_test_probe_hidden_relative_rms']:.2e} | {joint} |")
    table.extend(['', 'FLOPs are from the identical frozen validation models. The hidden probe uses the first 16 test images.'])
    directory = output / dataset
    write(directory / 'summary.json', dict(dataset=dataset, split='test', test_evaluated=True, rows=summary,
                                           pairs_per_group=pair_count, inputs_sha256=inputs))
    (directory / 'table.md').write_text('\n'.join(table + sections) + '\n')
    print('\n'.join(table), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', choices=PAIR_COUNTS, required=True)
    parser.add_argument('--group', choices=GROUPS)
    parser.add_argument('--pair', type=int)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--standing', type=Path)
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--pairs', type=int, choices=range(2, 6), help='Expected pairs for summary')
    parser.add_argument('--depth', type=int, choices=DEPTHS)
    parser.add_argument('--direct-paths', action='store_true',
                        help='Use a single CIFAR-10 group source root and pair merge directory')
    transforms = parser.add_mutually_exclusive_group()
    transforms.add_argument('--transform-seed', type=int,
                            help='Additionally score one random group action per official test image')
    transforms.add_argument('--all-actions', action='store_true',
                            help='Score every group action on every official test image')
    args = parser.parse_args()
    if args.summary:
        summarize(args.output, args.dataset, args.pairs)
        return
    if (args.group is None or args.source is None or args.standing is None
            or args.pair not in range(5)):
        parser.error('evaluation requires --group, --pair, --source and --standing')
    evaluate(args.dataset, args.group, args.pair, args.source, args.standing, args.output,
             args.transform_seed, args.direct_paths, args.depth, args.all_actions)


if __name__ == '__main__':
    main()
