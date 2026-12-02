"""Frozen-partition reconstruction ablations; never trains or submits jobs."""
import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import Subset

from common.runtime import artifact_path, inference_flops, save_checkpoint, seed_everything, write_json
from experiments.planar import residual_merging as residual
from experiments.planar import task_study as study
from training.planar.runtime import checkpoint_sha256, make_loader
from merging.planar.zipit import ZipMap, recalibrate_batch_norm


RIDGES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DEPTHS = (2, 4, 6)


def conditions(identity=False):
    result = [dict(id='sym_1e-04', symmetrize=True, ridge=1e-4, fit_views=4)]
    result += [dict(id=f'{kind}_{ridge:.0e}', symmetrize=kind == 'sym', ridge=ridge, fit_views=4)
               for kind in ('raw', 'sym') for ridge in RIDGES if (kind, ridge) != ('sym', 1e-4)]
    if identity:
        result += [dict(id=f'identity_{kind}_1e-04', symmetrize=kind == 'sym', ridge=1e-4, fit_views=1)
                   for kind in ('raw', 'sym')]
    return result


def heldout_indices(split, targets, excluded, count=1024, seed=20261110):
    """Keep complete images/views disjoint from ALL BN calibration images."""
    if count % 2 or count < 10:
        raise ValueError('Use an even holdout with at least ten images')
    generator = torch.Generator().manual_seed(seed)
    excluded = set(excluded)
    tasks = []
    for classes in study.TASKS.values():
        selected = []
        for i, label in enumerate(classes):
            candidates = [j for j in split['train'] if j not in excluded and int(targets[j]) == label]
            quota = count // 10 + int(i < (count // 2) % 5)
            if len(candidates) < quota:
                raise ValueError('Insufficient disjoint holdout images')
            order = torch.randperm(len(candidates), generator=generator)[:quota]
            selected.extend(candidates[j] for j in order)
        order = torch.randperm(len(selected), generator=generator)
        tasks.append([selected[j] for j in order])
    result = [j for pair in zip(*tasks) for j in pair]
    if (len(result) != count or len(set(result)) != count or set(result) & excluded
            or set(result) & set(split['validation'])):
        raise ValueError('Invalid or leaking holdout selection')
    return result


def map_errors(record, mapping):
    """Normalized raw SSE, decomposed by reconstructed source coordinates."""
    q = record['product'].double() / record['count']
    m, u = mapping.merge.double(), mapping.unmerge.double()
    error = torch.eye(len(q)) - u @ m
    energy = q.diag()
    sse = ((error @ q) * error).sum(1).clamp_min(0)
    half = len(q) // 2
    return dict(normalized_sse=float(sse.sum() / energy.sum().clamp_min(1e-30)),
                tasks={t: dict(sse=float(sse[a:b].sum()), energy=float(energy[a:b].sum()),
                              normalized_sse=float(sse[a:b].sum() / energy[a:b].sum().clamp_min(1e-30)))
                       for t, a, b in (('a', 0, half), ('b', half, len(q)))},
                observations=record['count'])


def reconstruction_diagnostics(records, heldout, mappings, anchors, identity_heldout=None):
    rows = []
    for i, (fit, test, mapping, anchor) in enumerate(zip(records, heldout, mappings, anchors)):
        m, u = mapping.merge.double(), mapping.unmerge.double()
        u0 = anchor.unmerge.double(); m0 = (u0 / u0.sum(0)).T
        anchored = ZipMap(m0, u, {})
        q = fit['product'].double() / fit['count']
        rho = residual.regular_actions(len(q)).double()
        symmetric = sum(g @ q @ g.T for g in rho) / len(rho)
        row = dict(interface=i, merge_shape=list(m.shape),
            fit=map_errors(fit, mapping), heldout=map_errors(test, mapping),
            anchored_fit=map_errors(fit, anchored), anchored_heldout=map_errors(test, anchored),
            mean_anchor_error=float((m0 @ u - torch.eye(len(m))).abs().max()),
            right_inverse_error=float((m @ u - torch.eye(len(m))).abs().max()),
            moment_symmetry_relative_change=float((symmetric-q).norm()/q.norm().clamp_min(1e-30)),
            decoder_norm=float(u.norm()), solver=mapping.metadata)
        if identity_heldout is not None:
            row['identity_heldout'] = map_errors(identity_heldout[i], mapping)
        rows.append(row)
    return rows


def read_reference(entry):
    directory = artifact_path(entry['reference'])
    for name, path in entry['frozen_files'].items():
        if checkpoint_sha256(Path(path['path'])) != path['sha256']:
            raise ValueError(f'Changed frozen input: {name}')
    protocol = json.loads((directory/'protocol.json').read_text())
    complete = json.loads((directory/'complete.json').read_text())
    if (not complete['all_passed'] or complete['check_only'] or complete['test_evaluated']
            or not complete.get('matched_matchers') or protocol['config'] != entry['config']
            or protocol['replicate'] != entry['replicate']):
        raise ValueError('Incomplete or incompatible reference')
    rows = json.loads((directory/'results.json').read_text())
    saved = torch.load(artifact_path(entry['frozen_files']['maps']['path']), map_location='cpu', weights_only=True)
    maps = {method: [ZipMap(v['merge'], v['unmerge'], v['metadata']) for v in sequence]
            for method, sequence in saved.items()}
    records = torch.load(artifact_path(entry['frozen_files']['statistics']['path']), map_location='cpu', weights_only=True)
    if len(records) != 9 or len(maps['official_scalar']) != 9:
        raise ValueError('Expected three streams plus six hidden maps')
    return protocol, rows, maps, records


def build_model(sources, variants, depth):
    # The two-block constructor takes [stage1 stream, hidden1, hidden2].
    selected = ({name: [maps[i] for i in (0,3,4)] for name,maps in variants.items()}
                if depth == 2 else variants)
    return residual.benchmark_model(sources, selected, 'scalar_fit_full', depth, None)


def run(entry, output, root, device, check_only=False):
    started = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    config = entry['config']
    torch.set_num_threads(config['training']['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(0)
    previous, reference_rows, variants, fit_records = read_reference(entry)
    native, sources, cal, validation, bn_ids, source_records = residual.inputs(
        config, artifact_path(entry['source']), root, device, entry['replicate'])
    def source_identity(records):
        return [dict(r, checkpoint=str(artifact_path(r['checkpoint']).resolve())) if 'checkpoint' in r else r for r in records]
    if source_identity(previous['sources']) != source_identity(source_records) or previous['calibration_indices'] != bn_ids:
        raise ValueError('Changed sources or calibration selection')
    split = json.loads((artifact_path(entry['source'])/'split_indices.json').read_text())
    ids = heldout_indices(split, cal.dataset.dataset.targets, bn_ids)
    holdout = make_loader(Subset(cal.dataset.dataset, ids), config['training'], device, 20261110)
    output.mkdir(parents=True)
    identity = entry['dataset'] == 'cifar10' and entry['width'] == 2
    count = min(128, len(ids)) if check_only else len(ids)
    hold_records = residual.collect_backbone_statistics(sources, holdout, device, count,
        config['merging']['samples_per_batch'])
    moments = dict(fit_four=fit_records, holdout_four=hold_records)
    if identity:
        moments['fit_identity'] = residual.collect_backbone_statistics(sources, cal, device,
            config['merging']['calibration_examples'], config['merging']['samples_per_batch'], rotations=False)
        moments['holdout_identity'] = residual.collect_backbone_statistics(sources, holdout, device, count,
            config['merging']['samples_per_batch'], rotations=False)
    torch.save(moments, output/'moments.pt')
    protocol = dict(entry=entry, sources=source_records, fit_indices=bn_ids[:config['merging']['calibration_examples']],
        bn_indices=bn_ids, holdout_indices=ids, holdout_collected_images=count, check_only=check_only,
        normalization='frozen official mean affine; same training-only BN reset',
        partitions_frozen=True, matching_repeated=False, source_training=False, test_evaluated=False,
        conditions=conditions(identity), shared_blocks=list(DEPTHS),
        implementation_sha256={str(p.relative_to(residual.ROOT)): checkpoint_sha256(p) for p in
            (Path(__file__).resolve(), Path(residual.__file__).resolve(), residual.ROOT/'common/reconstruction.py')})
    write_json(output/'protocol.json', protocol)
    images = next(iter(cal))[0][:config['merging']['probe_examples']].to(device)
    checks = residual.backbone_checks(native, sources, images)
    checks['partial'] = residual.structural_checks(native, sources, images, max_blocks=2)
    checks['middle'] = residual.stage_prefix_checks(sources, images)
    del native
    loader = (make_loader(Subset(validation.dataset, range(min(32, len(validation.dataset)))),
        config['training'], device, 0) if check_only else validation)
    rows, diagnostics, fitted = [], {}, {}
    diagnostics['unfitted'] = reconstruction_diagnostics(fit_records, hold_records,
        variants['official_scalar'], variants['official_scalar'], moments.get('holdout_identity'))
    for condition in conditions(identity):
        records = moments['fit_identity'] if condition['fit_views'] == 1 else fit_records
        maps = residual.fit_scalar_maps(records, variants['official_scalar'], condition['ridge'],
                                        symmetrize=condition['symmetrize'])
        if condition['id'] == 'sym_1e-04':
            for actual, expected in zip(maps, variants['scalar_fit_full']):
                torch.testing.assert_close(actual.merge, expected.merge, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(actual.unmerge, expected.unmerge, atol=2e-6, rtol=2e-6)
            checks['default_maps_reproduced'] = True
        diagnostics[condition['id']] = reconstruction_diagnostics(records, hold_records, maps,
            variants['official_scalar'], moments.get('holdout_identity'))
        fitted[condition['id']] = [dict(merge=m.merge, unmerge=m.unmerge, metadata=m.metadata) for m in maps]
    torch.save(fitted, output/'fitted_maps.pt')
    write_json(output/'reconstruction.json', diagnostics)
    checks['fitting_seconds'] = time.monotonic()-started
    # Source, Ward and equivariant rows remain explicit references, not grid candidates.
    references = [dict(r) for r in reference_rows if r['shared_blocks'] is None or
        (r['method'] in ('ward_fit_full', 'regular_full') and r['shared_blocks'] in DEPTHS
         and r.get('normalization_condition') == 'baseline')]
    write_json(output/'reference_rows.json', references)
    for depth in DEPTHS:
        baseline = next(r for r in reference_rows if r['method']=='official_scalar'
            and r['shared_blocks']==depth and r.get('normalization_condition')=='baseline')
        rows.append(dict(baseline, condition_id='unfitted', ridge=None, symmetrize=None,
                         fit_views=4, reused_reference=True))
    for condition in conditions(identity):
        maps = [ZipMap(v['merge'], v['unmerge'], v['metadata']) for v in fitted[condition['id']]]
        current = dict(variants, scalar_fit_full=maps)
        for depth in DEPTHS:
            tick = time.monotonic()
            destination = output/condition['id']/f'block{depth}'
            destination.mkdir(parents=True)
            model = build_model(sources, current, depth).to(device)
            bn_count = config['merging']['recalibration_examples']
            if check_only and condition['id']!='sym_1e-04':
                bn_count = min(128, bn_count)
            recalibrate_batch_norm(model, cal, device, bn_count)
            model.eval()
            checkpoint = destination/'model.pt'
            save_checkpoint(checkpoint, model, dict(condition=condition, shared_blocks=depth, config=config))
            restored = build_model(sources, current, depth).to(device)
            restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['state_dict'], strict=True)
            restored.eval()
            with torch.inference_mode():
                torch.testing.assert_close(restored(images), model(images), atol=3e-5, rtol=3e-4)
            metrics, predictions = study.evaluate(restored, loader, device)
            prior = next(r for r in reference_rows if r['method']=='scalar_fit_full'
                and r['shared_blocks']==depth and r.get('normalization_condition')=='baseline')
            if condition['id']=='sym_1e-04':
                cached = torch.load(artifact_path(prior['artifact_directory'])/'scalar_fit_full_predictions.pt', weights_only=True)
                n = len(predictions['labels'])
                torch.testing.assert_close(predictions['labels'], cached['labels'][:n], atol=0, rtol=0)
                torch.testing.assert_close(predictions['logits'], cached['logits'][:n], atol=6e-5, rtol=5e-4)
                if not check_only and abs(metrics['mean_task_accuracy']-prior['mean_task_accuracy']) > 1e-4:
                    raise AssertionError('Default accuracy did not reproduce')
                checks[f'default_block{depth}_predictions_reproduced'] = True
            if depth==6 and (hasattr(restored,'sources') or hasattr(restored,'suffixes')):
                raise AssertionError('Full merge retains source backbones')
            if condition['id']=='sym_1e-04':
                flops = inference_flops(restored, images[:1])
                if flops['total'] != prior['inference_flops']['total']:
                    raise AssertionError('Changed executed architecture')
            row = dict(prior, **metrics, condition_id=condition['id'], ridge=condition['ridge'],
                symmetrize=condition['symmetrize'], fit_views=condition['fit_views'],
                reused_reference=False, strict_reload_passed=True, seconds=time.monotonic()-tick,
                artifact_directory=str(destination.resolve()), source_training=False,
                reconstruction_file=str((output/'reconstruction.json').resolve()))
            torch.save(predictions, destination/'predictions.pt')
            rows.append(row)
            write_json(output/'results.json', rows)
            print(f"{condition['id']}/block{depth}: {100*metrics['mean_task_accuracy']:.3f}%", flush=True)
            del model, restored
    write_json(output/'checks.json', checks)
    write_json(output/'complete.json', dict(all_passed=True, check_only=check_only, rows=len(rows),
        expected_rows=3*(len(conditions(identity))+1), source_training=False, test_evaluated=False,
        seconds=time.monotonic()-started))


def summarize(manifest_path, output):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = json.loads(manifest_path.read_text())
    if output.exists():
        raise FileExistsError(output)
    rows, references, diagnostics = [], [], []
    for entry in manifest['entries']:
        directory = Path(entry['output'])
        complete = json.loads((directory/'complete.json').read_text())
        protocol = json.loads((directory/'protocol.json').read_text())
        current = json.loads((directory/'results.json').read_text())
        identity = entry['dataset']=='cifar10' and entry['width']==2
        expected = {(c['id'], d) for c in conditions(identity) for d in DEPTHS} | {('unfitted',d) for d in DEPTHS}
        if (not complete['all_passed'] or complete['check_only'] or complete['test_evaluated']
                or protocol['entry'] != entry or len(current)!=len(expected)
                or {(r['condition_id'],r['shared_blocks']) for r in current}!=expected):
            raise ValueError('Incomplete ablation cohort')
        read_reference(entry)
        for source in protocol['sources']:
            if checkpoint_sha256(Path(source['checkpoint'])) != source['sha256']:
                raise ValueError('Changed source checkpoint')
        info = dict(dataset=entry['dataset'], width=entry['width'], replicate=entry['replicate'])
        rows += [dict(r, **info) for r in current]
        references += [dict(r, **info) for r in json.loads((directory/'reference_rows.json').read_text())]
        for condition, values in json.loads((directory/'reconstruction.json').read_text()).items():
            diagnostics += [dict(v, condition_id=condition, **info) for v in values]
    if len(rows)!=657 or len({(r['dataset'],r['width'],r['replicate']) for r in rows})!=19:
        raise ValueError('Wrong declared 19-pair cohort')
    metrics = ('joint_accuracy','task_a_accuracy','task_b_accuracy','mean_task_accuracy','mean_invariance_error')
    def stats(values):
        return dict(mean=statistics.mean(values), sample_std=statistics.stdev(values) if len(values)>1 else 0.)
    groups, paired = [], []
    keys = sorted({(r['dataset'],r['width'],r['shared_blocks'],r['condition_id']) for r in rows})
    for dataset,width,depth,condition in keys:
        selected = [r for r in rows if (r['dataset'],r['width'],r['shared_blocks'],r['condition_id'])==(dataset,width,depth,condition)]
        if len({r['replicate'] for r in selected}) != len(selected):
            raise ValueError('Duplicate pair')
        groups.append(dict(dataset=dataset,width=width,shared_blocks=depth,condition_id=condition,
            pairs=len(selected),flops_g=selected[0]['inference_flops']['total']/1e9,
            **{key:stats([r[key] for r in selected]) for key in metrics}))
        differences=[]
        for r in selected:
            baseline=next(v for v in rows if (v['dataset'],v['width'],v['shared_blocks'],v['replicate'],v['condition_id'])==(dataset,width,depth,r['replicate'],'unfitted'))
            differences.append(dict(replicate=r['replicate'],difference_pp=100*(r['mean_task_accuracy']-baseline['mean_task_accuracy'])))
        paired.append(dict(dataset=dataset,width=width,shared_blocks=depth,condition_id=condition,
            paired_rows=differences,**stats([v['difference_pp'] for v in differences])))
    output.mkdir(parents=True)
    write_json(output/'summary.json',dict(rows=rows,reference_rows=references,groups=groups,
        paired_vs_unfitted=paired,reconstruction=diagnostics,test_evaluated=False))
    flat=[{k:v for k,v in g.items() if not isinstance(v,dict)} | {f'{k}_{part}':v[part] for k,v in g.items() if isinstance(v,dict) for part in ('mean','sample_std')} for g in groups]
    with (output/'curves.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# Frozen-partition fitting ablations','',
        'Default: relative ridge 1e-4, symmetrized moments. Validation/four input rotations; mean ± sample SD across pairs.',
        'H is excluded from fitting/matching/BN but was available during source training. Test remains reserved.','']
    for dataset,width in sorted({(r['dataset'],r['width']) for r in rows}):
        fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
        for column,depth in enumerate(DEPTHS):
            lines += [f'## {dataset}, width {width}, {depth} shared blocks','',
                '| Method | FLOPs (G) | Joint (%) | Task A (%) | Task B (%) | Avg (%) | Invariance error |',
                '|---|---:|---:|---:|---:|---:|---:|']
            for label,method,condition in [('Model A','model_a',None),('Model B','model_b',None),
                ('ZipIt','official_scalar','unfitted'),('ZipIt + fit (raw)','scalar_fit_full','raw_1e-04'),
                ('ZipIt + fit (sym, default)','scalar_fit_full','sym_1e-04'),
                ('Scalar Ward + fit','ward_fit_full',None),('Equivariant ZipIt','regular_full',None)]:
                selected=[r for r in (references if condition is None else rows) if r['dataset']==dataset and r['width']==width and r['method']==method and
                    (r['shared_blocks'] is None or r['shared_blocks']==depth) and (condition is None or r['condition_id']==condition)]
                cells=[f'{100*statistics.mean(r[k] for r in selected):.2f} ± {100*statistics.stdev(r[k] for r in selected):.2f}' for k in metrics[:4]]
                if method=='model_a':cells[2]+='*'
                if method=='model_b':cells[1]+='*'
                if any(not r.get('partition_duplicate_diagnostic',{}).get('mean_copy_recovery_passed',True) for r in selected):label+='†'
                lines.append(f"| {label} | {selected[0]['inference_flops']['total']/1e9:.3f} | "+' | '.join(cells)+f" | {statistics.mean(r['mean_invariance_error'] for r in selected):.2e} |")
            lines += ['', '| Ridge | Raw fit Avg (%) | Sym fit Avg (%) |','|---|---:|---:|']
            for ridge in RIDGES:
                values=[next(g for g in groups if (g['dataset'],g['width'],g['shared_blocks'],g['condition_id'])==(dataset,width,depth,f'{kind}_{ridge:.0e}')) for kind in ('raw','sym')]
                lines.append(f"| {ridge:.0e} | "+' | '.join(f"{100*g['mean_task_accuracy']['mean']:.2f} ± {100*g['mean_task_accuracy']['sample_std']:.2f}" for g in values)+' |')
            for kind,color in [('raw','#d95f02'),('sym','#7570b3')]:
                curve=[next(g for g in groups if (g['dataset'],g['width'],g['shared_blocks'],g['condition_id'])==(dataset,width,depth,f'{kind}_{a:.0e}')) for a in RIDGES]
                axes[column].errorbar(RIDGES,[100*g['mean_task_accuracy']['mean'] for g in curve],
                    yerr=[100*g['mean_task_accuracy']['sample_std'] for g in curve],label=kind,color=color,marker='o',capsize=3)
            base=next(g for g in groups if (g['dataset'],g['width'],g['shared_blocks'],g['condition_id'])==(dataset,width,depth,'unfitted'))
            axes[column].axhline(100*base['mean_task_accuracy']['mean'],color='gray',linestyle='--',label='unfitted')
            axes[column].set(xscale='log',xlabel='Relative ridge',ylabel='Task-average accuracy (%)',title=f'{depth} shared blocks');axes[column].grid(alpha=.2)
        axes[0].legend();fig.suptitle(f'{dataset}, width {width}');fig.tight_layout()
        for suffix in ('png','pdf'):fig.savefig(output/f'{dataset}_width{width}_ridge.{suffix}',dpi=180)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for condition,color in [('raw_1e-04','#d95f02'),('sym_1e-04','#7570b3')]:
        selected=[d for d in diagnostics if d['condition_id']==condition]
        for axis,split in zip(axes,('fit','heldout')):
            baseline=[next(v for v in diagnostics if (v['dataset'],v['width'],v['replicate'],v['interface'],v['condition_id'])==(d['dataset'],d['width'],d['replicate'],d['interface'],'unfitted')) for d in selected]
            axis.scatter([d[split]['normalized_sse'] for d in baseline],[d[split]['normalized_sse'] for d in selected],s=15,alpha=.6,label=condition,color=color)
            axis.set(xlabel='Unfitted normalized SSE',ylabel='Fitted normalized SSE',title=split)
            limit=max(axis.get_xlim()[1],axis.get_ylim()[1]);axis.plot([0,limit],[0,limit],color='gray',linestyle='--')
            axis.grid(alpha=.2)
    axes[0].legend();fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'reconstruction_generalization.{suffix}',dpi=180)
    plt.close(fig)
    def pooled_error(values, split):
        numerator=denominator=0.
        for value in values:
            current=value[split]
            numerator+=current['observations']*sum(t['sse'] for t in current['tasks'].values())
            denominator+=current['observations']*sum(t['energy'] for t in current['tasks'].values())
        return numerator/max(denominator,1e-30)
    association=[]
    for row in rows:
        if row['condition_id']=='unfitted' or row['fit_views']!=4:continue
        selected={0,3,4} if row['shared_blocks']==2 else ({0,1,3,4,5,6} if row['shared_blocks']==4 else set(range(9)))
        def diagnostic_values(condition):
            return [d for d in diagnostics if d['dataset']==row['dataset'] and d['width']==row['width']
                and d['replicate']==row['replicate'] and d['condition_id']==condition and d['interface'] in selected]
        baseline=next(r for r in rows if (r['dataset'],r['width'],r['replicate'],r['shared_blocks'],r['condition_id'])==
            (row['dataset'],row['width'],row['replicate'],row['shared_blocks'],'unfitted'))
        association.append(dict(dataset=row['dataset'],width=row['width'],replicate=row['replicate'],
            shared_blocks=row['shared_blocks'],condition_id=row['condition_id'],interfaces=sorted(selected),
            heldout_sse_change=pooled_error(diagnostic_values(row['condition_id']),'heldout')-pooled_error(diagnostic_values('unfitted'),'heldout'),
            accuracy_change_pp=100*(row['mean_task_accuracy']-baseline['mean_task_accuracy'])))
    write_json(output/'reconstruction_accuracy.json',association)
    fig,ax=plt.subplots(figsize=(8,5))
    for dataset,width in sorted({(r['dataset'],r['width']) for r in rows}):
        values=[r for r in association if (r['dataset'],r['width'])==(dataset,width)]
        ax.scatter([r['heldout_sse_change'] for r in values],[r['accuracy_change_pp'] for r in values],
                   label=f'{dataset} width {width}',s=16,alpha=.5)
        fig2,axis=plt.subplots(figsize=(7,4))
        for kind,color in [('raw','#d95f02'),('sym','#7570b3')]:
            for split,style in [('fit','-'),('heldout','--')]:
                means,errors=[],[]
                for ridge in RIDGES:
                    selected=[d for d in diagnostics if (d['dataset'],d['width'],d['condition_id'])==(dataset,width,f'{kind}_{ridge:.0e}')]
                    values=[pooled_error([d for d in selected if d['replicate']==pair],split) for pair in sorted({d['replicate'] for d in selected})]
                    means.append(statistics.mean(values));errors.append(statistics.stdev(values))
                axis.errorbar(RIDGES,means,yerr=errors,label=f'{kind}: {split}',color=color,linestyle=style,marker='o',capsize=3)
        axis.set(xscale='log',xlabel='Relative ridge',ylabel='Energy-weighted normalized SSE',title=f'{dataset}, width {width}, all nine interfaces')
        axis.grid(alpha=.2);axis.legend();fig2.tight_layout()
        for suffix in ('png','pdf'):fig2.savefig(output/f'{dataset}_width{width}_reconstruction_ridge.{suffix}',dpi=180)
        plt.close(fig2)
    ax.axhline(0,color='gray',linewidth=1);ax.axvline(0,color='gray',linewidth=1)
    ax.set(xlabel='Held-out normalized SSE change (fitted − unfitted)',ylabel='Task-average accuracy change (pp)',
        title='Reconstruction and prediction changes; descriptive association')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    for suffix in ('png','pdf'):fig.savefig(output/f'reconstruction_accuracy.{suffix}',dpi=180)
    plt.close(fig)
    lines += ['', '*Absent opposite-task head. †Initial-partition mean/copy duplicate diagnostic failed; not a fitted-map recovery measurement.',
        'All ridge/identity-view conditions and per-interface held-out diagnostics are in summary.json/curves.csv. No per-seed winner selection.','']
    (output/'report.md').write_text('\n'.join(lines))
    write_json(output/'complete.json',dict(all_passed=True,rows=len(rows),pairs=19,source_training=False,test_evaluated=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','summary'))
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--data-root',type=Path,default=residual.ROOT/'data')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    if args.command=='summary':
        torch.set_num_threads(2)
        summarize(args.manifest,args.output_dir or Path(manifest['summary']))
    else:
        if args.index is None or not 0<=args.index<len(manifest['entries']):parser.error('Select a declared pair index')
        entry=manifest['entries'][args.index]
        run(entry,args.output_dir or Path(entry['output']),args.data_root,torch.device(args.device),args.check_only)


if __name__=='__main__':
    main()
