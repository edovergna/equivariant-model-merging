"""Score frozen ModelNet40 standing comparisons on the official test meshes."""
import argparse
from pathlib import Path

from evaluation.planar_test import LABELS, digest, read, write


def prepare(source, archive, output, workers):
    from common.runtime import artifact_path
    from training.modelnet40.data import OFFICIAL_COUNTS, cache_voxels, index_archive

    source = artifact_path(source)
    frozen = read(source / 'protocol.json')
    archive_hash = digest(archive)
    if archive_hash != frozen['archive_sha256']:
        raise ValueError('ModelNet40 archive differs from the training archive')
    indexed = index_archive(archive)['test']
    labels = frozen['labels']
    label_ids = {name: index for index, name in enumerate(labels)}
    members = [[member, label_ids[category]] for (category, _), member in sorted(indexed.items())]
    used = {member for rows in frozen['members'].values() for member, _ in rows}
    if used.intersection(indexed.values()) or len(members) != OFFICIAL_COUNTS['test']:
        raise ValueError('Unexpected official test mesh membership')
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(archive_sha256=archive_hash, members=members, labels=labels, split='test',
                    voxelization=frozen['config']['voxelization'])
    protocol = output / 'protocol.json'
    if protocol.exists() and read(protocol) != metadata:
        raise ValueError('Existing test cache has a different protocol')
    cache = output / 'test.npy'
    cache_voxels(archive, members, cache, **metadata['voxelization'], workers=workers)
    write(protocol, metadata)
    write(output / 'ready.json', dict(protocol_sha256=digest(protocol), voxel_sha256=digest(cache)))
    print(f'Prepared {len(members)} official ModelNet40 test meshes', flush=True)


def evaluate(source, validation, cache, output, transform_seed=None, *, all_actions=False, methods=None):
    if all_actions and transform_seed is not None:
        raise ValueError('Choose random transforms or exhaustively score all actions')
    import torch

    from merging.baselines import STRUCTURED
    from common.runtime import artifact_path, seed_everything
    from evaluation.protocol import (
        accuracy_metrics, all_action_accuracy_metrics, prediction_correctness, transform_batches,
    )
    from training.volumetric.cube import act, rotate, rotation_group
    from merging.volumetric.merge import Merged
    from training.volumetric.runtime import loader
    from merging.volumetric.baselines import MAP_IDS, METHODS, PARENTS, atomic_torch_save, project
    from evaluation.volumetric import Ensemble, classification, loaded_maps, raw_outputs, scores
    from merging.volumetric.modelnet40 import EvaluationVoxels, load_source

    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')

    source, validation, cache = map(artifact_path, (source, validation, cache))
    source_protocol = source / 'protocol.json'
    source_hash = digest(source_protocol)
    frozen = read(source_protocol)
    config, tasks = frozen['config'], frozen['task_ids']
    group = config['model'].get('group_name', 'O')
    protocol_path = validation / 'protocol.json'
    protocol = read(protocol_path)
    if (protocol['training_protocol_sha256'] != source_hash or protocol['split'] != 'validation'
            or protocol['test_evaluated'] or protocol['task_ids'] != tasks):
        raise ValueError('Standing comparison does not match the frozen source protocol')
    depth = protocol['shared_blocks']
    test_spec = read(cache / 'protocol.json')
    test_ready = read(cache / 'ready.json')
    test_file = cache / 'test.npy'
    if (test_ready['protocol_sha256'] != digest(cache / 'protocol.json')
            or test_ready['voxel_sha256'] != digest(test_file)
            or test_spec['archive_sha256'] != frozen['archive_sha256']
            or test_spec['voxelization'] != config['voxelization']
            or test_spec['labels'] != frozen['labels']):
        raise ValueError('Test preprocessing differs from the frozen source protocol')

    valid_file = source / 'validation.npy'
    if digest(valid_file) != protocol['voxel_sha256']['validation']:
        raise ValueError('Frozen validation voxels differ')
    all_ids = sorted(sum(tasks, []))
    valid = EvaluationVoxels(valid_file, frozen['members']['validation'], all_ids)
    image = valid[0][0][None].to(device)
    models, hashes, _ = zip(*(load_source(source, i, config, ids, source_hash, device, image)
                              for i, ids in enumerate(tasks)))
    if list(hashes) != protocol['source_sha256']:
        raise ValueError('Expected the validation-selected source checkpoints')
    maps_path = validation / 'maps.pt'
    maps_hash = digest(maps_path)
    if maps_hash != read(validation / 'map_diagnostics.json')['maps_sha256']:
        raise ValueError('Frozen maps differ')
    variants = loaded_maps(maps_path)

    reference_path = validation / 'results.json'
    references = read(reference_path)
    if [row['method'] for row in references] != list(METHODS):
        raise ValueError('Standing comparison is missing baseline rows')
    if methods is not None:
        if set(methods) - set(METHODS):
            raise ValueError('Unknown ModelNet40 test method')
        references = [row for row in references if row['method'] in methods]
    reference_hash = digest(reference_path)
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(split='test', test_evaluated=True, group=group, shared_blocks=depth,
                    target_scalar_channels=protocol['target_scalar_channels'],
                    source_sha256=list(hashes), maps_sha256=maps_hash, test_voxel_sha256=test_ready['voxel_sha256'],
                    validation_protocol_sha256=digest(protocol_path), validation_results_sha256=reference_hash)
    if transform_seed is not None:
        manifest['transform_seed'] = transform_seed
    if all_actions:
        manifest['all_actions'] = True
    if methods is not None:
        manifest['methods'] = [row['method'] for row in references]
    output_protocol = output / 'protocol.json'
    if output_protocol.exists() and read(output_protocol) != manifest:
        raise ValueError('Existing test output refers to different checkpoints')
    write(output_protocol, manifest)
    batch_size = protocol['batch_size']
    selected = {row['method'] for row in references}
    test = {'all': EvaluationVoxels(test_file, test_spec['members'], all_ids)}
    test.update({method: EvaluationVoxels(test_file, test_spec['members'], ids)
                 for method, ids in zip(('source_a', 'source_b'), tasks) if method in selected})
    batches = {key: [(images.to(device), labels) for images, labels in loader(data, batch_size)]
               for key, data in test.items()}

    _, rotations = rotation_group(group)
    transformed = {}
    if transform_seed is not None:
        actions = tuple(lambda x, action=action: rotate(x, action) for action in rotations)
        for view, data in test.items():
            transformed[view] = transform_batches(batches[view], actions, transform_seed,
                                                  (data.ids, len(test_spec['members'])))

    def build(method):
        key = MAP_IDS[method]
        anchor = {'scalar_fit': 'scalar', 'regular_fit': 'regular'}.get(key, key)
        return Merged(models, variants[key], variants[anchor], depth, method in STRUCTURED)

    rows = []
    for baseline in references:
        method = baseline['method']
        row = dict(method=method, status=baseline['status'], split='test', test_evaluated=False,
                   checkpoint_sha256=baseline.get('checkpoint_sha256'))
        if baseline['source_sha256'] != list(hashes) or baseline['test_evaluated']:
            raise ValueError(f'Unexpected validation reference for {method}')
        if baseline['status'] != 'complete':
            rows.append(dict(row, reason=baseline['reason']))
            continue
        result_path = output / f'{method}.json'
        prediction_path = output / f'{method}_predictions.pt'
        if result_path.exists():
            previous = read(result_path)
            if (previous['checkpoint_sha256'] != row['checkpoint_sha256']
                    or previous['prediction_sha256'] != digest(prediction_path)):
                raise ValueError(f'Saved test result differs for {method}')
            rows.append(previous)
            continue
        classes, sample, view = tasks, valid, 'all'
        if method in ('source_a', 'source_b'):
            i = ('source_a', 'source_b').index(method)
            model, classes, view = models[i], [tasks[i]], method
            sample = EvaluationVoxels(valid_file, frozen['members']['validation'], tasks[i])
        elif method == 'ensemble':
            model = Ensemble(models)
        else:
            checkpoint = validation / f'{method}.pt'
            if digest(checkpoint) != row['checkpoint_sha256']:
                raise ValueError(f'Frozen checkpoint differs for {method}')
            parent = PARENTS.get(method)
            model = build(parent or method)
            if parent:
                model = project(model, group)
            state = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
            if (state['maps_sha256'] != maps_hash or state['source_sha256'] != list(hashes)
                    or state['predecessor'] != baseline.get('predecessor')):
                raise ValueError(f'Frozen merge provenance differs for {method}')
            model.load_state_dict(state['state_dict'], strict=True)
            del state
        validation_predictions = validation / f'{method}_predictions.pt'
        if digest(validation_predictions) != baseline['prediction_sha256']:
            raise ValueError(f'Validation probe predictions differ for {method}')
        saved = torch.load(validation_predictions, weights_only=True, map_location='cpu')
        x, y = next(iter(loader(sample, batch_size)))
        if not torch.equal(y, saved['labels'][:len(y)]):
            raise ValueError(f'Validation sample order differs for {method}')
        with torch.inference_mode():
            model.eval()
            sanity = tuple(z.cpu() for z in raw_outputs(model(x.to(device))))
            expected = tuple(z[:len(y)] for z in saved['logits'])
            torch.testing.assert_close(sanity, expected, rtol=5e-4, atol=3e-4)
            labels = torch.cat([y for _, y in batches[view]])
            raw = [tuple(z.cpu() for z in raw_outputs(model(x))) for x, _ in batches[view]]
            logits = tuple(torch.cat(head) for head in zip(*raw))
            _, _, predicted = scores(logits, labels, classes, 'specialist')
            probe = torch.cat([x for x, _ in batches[view][:2]])[:16]
            probe_terms = {}
            output_error = 0.0
            for images in probe.split(2):
                reference_trace = {}
                reference_logits = raw_outputs(model(images, reference_trace))
                for index, rotation in enumerate(rotations):
                    trace = {}
                    rotated = raw_outputs(model(rotate(images, rotation), trace))
                    output_error = max(output_error, *(float((x - y).abs().max())
                                                       for x, y in zip(reference_logits, rotated)))
                    for key, feature in reference_trace.items():
                        expected = act(feature, index, group)
                        previous = probe_terms.get((index, key), (0.0, 0.0))
                        probe_terms[index, key] = (
                            previous[0] + float((expected - trace[key]).square().sum()),
                            previous[1] + float(expected.square().sum()),
                        )
            hidden_error = max((error / max(norm, 1e-24)) ** 0.5
                               for error, norm in probe_terms.values())
            action_logits = None
            if all_actions:
                views = [logits]
                for rotation in rotations[1:]:
                    raw = [tuple(z.cpu() for z in raw_outputs(model(rotate(x, rotation))))
                           for x, _ in batches[view]]
                    views.append(tuple(torch.cat(head) for head in zip(*raw)))
                action_logits = tuple(torch.stack(head) for head in zip(*views))
            transformed_logits, transform_ids = None, None
            if transform_seed is not None:
                transformed_batches, transform_ids = transformed[view]
                raw = [tuple(z.cpu() for z in raw_outputs(model(x))) for x, _ in transformed_batches]
                transformed_logits = tuple(torch.cat(head) for head in zip(*raw))
        metrics = classification(predicted, labels, sorted(sum(classes, [])))
        task_results = {}
        for ids in classes:
            mask = torch.isin(labels, torch.as_tensor(ids))
            task_results[str(tasks.index(ids))] = classification(predicted[mask], labels[mask], ids)
        predictions = dict(logits=logits, labels=labels, predictions=predicted,
                           archive_rows=torch.as_tensor(test[view].ids.copy()))
        transformed_metrics = None
        if transformed_logits is not None:
            transformed_metrics = accuracy_metrics(transformed_logits, labels, classes)
            predictions.update(transformed_logits=transformed_logits, transform_ids=transform_ids)
        if all_actions:
            transformed_metrics = all_action_accuracy_metrics(action_logits, labels, classes, rotations)
            correct_by_task, _ = prediction_correctness(action_logits, labels, classes)
            correct = torch.cat(correct_by_task, -1)
            pooled = correct.double().mean(-1)
            transformed_metrics.update(
                accuracy=float(pooled.mean()),
                all_actions_accuracy=float(correct.all(0).double().mean()),
            )
            for action, accuracy in zip(transformed_metrics['by_action'], pooled):
                action['accuracy'] = float(accuracy)
            predictions.update(action_logits=action_logits, action_ids=list(rotations))
        atomic_torch_save(predictions, prediction_path)
        row.update(metrics, **accuracy_metrics(logits, labels, classes),
                   transformed=transformed_metrics, by_task=task_results, test_evaluated=True,
                   test_probe_hidden_relative_rms=hidden_error,
                   test_probe_logit_invariance_max_abs=output_error,
                   validation_accuracy=baseline['accuracy'], flops=baseline['resources']['flops']['total'],
                   prediction_sha256=digest(prediction_path), validation_prediction_sha256=baseline['prediction_sha256'])
        write(result_path, row)
        rows.append(row)
        print(f'{group} depth={depth} {method}: {100 * row["accuracy"]:.2f}%', flush=True)
        del model
    write(output / 'results.json', rows)
    write(output / 'complete.json', dict(passed=True, scored=sum(r['test_evaluated'] for r in rows)))


def summarize(manifest, output):
    cases = read(manifest)
    results, missing = {}, []
    for case in cases:
        name = case['name']
        root = output / name
        if not (root / 'complete.json').exists() or not read(root / 'complete.json')['passed']:
            missing.append(name)
            continue
        rows = read(root / 'results.json')
        results[name] = {row['method']: row for row in rows}
    table = ['# ModelNet40 official test results', '',
             'Pooled task-aware accuracy (%) on 2,468 official test meshes. Source rows give own-task accuracy.',
             'Each column uses one source pair. Daggers mark rows that failed the validation symmetry gate.',
             '', '| Method | ' + ' | '.join(results) + ' |',
             '|---|' + '---:|' * len(results)]
    for method, label in LABELS.items():
        cells = [f'{r["accuracy"] * 100:.2f}' if r['test_evaluated'] else '†' if r['status'] == 'failed' else '—'
                 for rows in results.values() if (r := rows[method])]
        table.append('| ' + ' | '.join([label, *cells]) + ' |')
    if missing:
        table.extend(['', 'Pending comparisons: ' + ', '.join(missing) + '.'])
    for name, rows in results.items():
        table.extend(['', f'## {name}', '', '| Method | Test (%) | Validation (%) | Change (pp) | GFLOPs |',
                      '|---|---:|---:|---:|---:|'])
        for method, label in LABELS.items():
            r = rows[method]
            if r['test_evaluated']:
                test, val = r['accuracy'] * 100, r['validation_accuracy'] * 100
                table.append(f'| {label} | {test:.2f} | {val:.2f} | {test-val:+.2f} | {r["flops"]/1e9:.2f} |')
            elif r['status'] == 'failed':
                table.append(f'| {label} † | — | — | — | — |')
    (output / 'table.md').write_text('\n'.join(table) + '\n')
    write(output / 'summary.json', dict(split='test', cases=results, missing=missing))
    print('\n'.join(table[:len(LABELS) + 7]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('source', type=Path)
    prep.add_argument('archive', type=Path)
    prep.add_argument('output', type=Path)
    prep.add_argument('--workers', type=int, default=8)
    ev = sub.add_parser('evaluate')
    ev.add_argument('manifest', type=Path)
    ev.add_argument('cache', type=Path)
    ev.add_argument('output', type=Path)
    ev.add_argument('index', type=int)
    transformations = ev.add_mutually_exclusive_group()
    transformations.add_argument('--transform-seed', type=int)
    transformations.add_argument('--all-actions', action='store_true')
    ev.add_argument('--method', action='append', dest='methods')
    sm = sub.add_parser('summary')
    sm.add_argument('manifest', type=Path)
    sm.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.archive, args.output, args.workers)
    elif args.command == 'evaluate':
        case = read(args.manifest)[args.index]
        evaluate(Path(case['source']), Path(case['validation']), args.cache, args.output / case['name'],
                 args.transform_seed, all_actions=args.all_actions, methods=args.methods)
    else:
        summarize(args.manifest, args.output)


if __name__ == '__main__':
    main()
