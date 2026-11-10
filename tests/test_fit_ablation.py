"""Scientific controls for frozen fits and merging-only holdouts."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from common.reconstruction import fit_decoder
from experiments.mnist import fit_ablation as ablation
from experiments.mnist import residual_merging as residual
from experiments.mnist.residual import build_residual_model, load_config
from experiments.mnist.zipit import ZipMap


class FittingAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_holdout_excludes_all_bn_and_validation_images_and_is_balanced(self):
        labels = torch.arange(12000) % 10
        split = dict(train=list(range(11000)), validation=list(range(11000, 12000)))
        excluded = list(range(4096))
        ids = ablation.heldout_indices(split, labels, excluded)
        self.assertEqual(ids, ablation.heldout_indices(split, labels, excluded))
        self.assertFalse(set(ids) & set(excluded + split['validation']))
        self.assertEqual(len(set(ids)), 1024)
        counts = torch.bincount(labels[ids], minlength=10)
        self.assertEqual(int(counts[:5].sum()), 512)
        self.assertLessEqual(int(counts.max()-counts.min()), 1)

    def test_raw_fit_is_the_unconstrained_solver_and_sym_default_is_unchanged(self):
        torch.manual_seed(291)
        x = torch.randn(200, 8).double() * torch.arange(1, 9)
        record = dict(sum=x.sum(0), product=x.T@x, count=len(x))
        u0 = torch.eye(4).repeat(2, 1)
        anchor = ZipMap(u0.T/2, u0, {})
        m, u, _ = fit_decoder(record['product']/len(x), u0, ridge=1e-4)
        raw = residual.fit_scalar_maps([record], [anchor], symmetrize=False)[0]
        torch.testing.assert_close(raw.merge, m.float(), atol=0, rtol=0)
        torch.testing.assert_close(raw.unmerge, u.float(), atol=0, rtol=0)
        legacy = residual.fit_scalar_maps([record], [anchor])[0]
        explicit = residual.fit_scalar_maps([record], [anchor], symmetrize=True)[0]
        torch.testing.assert_close(legacy.merge, explicit.merge, atol=0, rtol=0)
        self.assertGreater(float((legacy.merge-raw.merge).norm()), .01)
        self.assertEqual(len(ablation.conditions()), 10)
        self.assertEqual(len(ablation.conditions(True)), 12)
        self.assertEqual(len({c['id'] for c in ablation.conditions(True)}), 12)

    def test_raw_reconstruction_and_source_energy_match_direct_residuals(self):
        torch.manual_seed(61)
        x = torch.randn(100, 8).double()
        record = dict(product=x.T@x, count=len(x))
        u = torch.eye(4).repeat(2, 1).double(); m = u.T/2
        result = ablation.map_errors(record, ZipMap(m,u,{}))
        errors = x-x@m.T@u.T
        self.assertAlmostEqual(result['normalized_sse'], float(errors.square().sum()/x.square().sum()))
        self.assertAlmostEqual(result['tasks']['b']['sse'], float(errors[:,4:].square().sum()/len(x)))

    def test_small_existing_source_grid_collects_holdout_and_reloads_real_models(self):
        torch.manual_seed(232)
        config = load_config(Path('configs/mnist/stage2_residual_mnist_c4.json'))
        config['training'].update(seeds=[0], batch_size=8, num_workers=0, threads=2)
        config['architecture']['fields'] = [1,2,4]
        config['merging'].update(calibration_examples=8,recalibration_examples=8,probe_examples=2,samples_per_batch=16)
        native = [build_residual_model(config['architecture'])[0].eval() for _ in range(2)]
        sources = [residual.TensorResidual(m).eval() for m in native]
        data = TensorDataset(torch.randn(1220,1,29,29),torch.arange(1220)%10)
        data.targets = data.tensors[1]
        cal = DataLoader(Subset(data,range(8)),batch_size=8)
        val = DataLoader(Subset(data,range(1200,1220)),batch_size=8)
        records = residual.collect_backbone_statistics(sources,cal,torch.device('cpu'),8,16)
        anchors = residual.backbone_control_maps(sources[0])
        fitted = residual.fit_scalar_maps(records,anchors)
        variants = dict(official_scalar=anchors,scalar_fit_full=fitted)
        rows = []
        for depth in ablation.DEPTHS:
            for method in ('official_scalar','scalar_fit_full'):
                model = ablation.build_model(sources,dict(variants,scalar_fit_full=variants[method]),depth).eval()
                rows.append(dict(method=method, shared_blocks=depth, normalization_condition='baseline',
                    inference_flops=ablation.inference_flops(model,torch.randn(1,1,29,29)),
                    partition_duplicate_diagnostic=dict(mean_copy_recovery_passed=True)))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for row in rows:
                if row['method']=='scalar_fit_full':
                    model=ablation.build_model(sources,variants,row['shared_blocks'])
                    ablation.recalibrate_batch_norm(model,cal,torch.device('cpu'),8)
                    model.eval()
                    metrics,predictions=ablation.study.evaluate(model,val,torch.device('cpu'))
                    directory=root/f"cached_block{row['shared_blocks']}";directory.mkdir()
                    torch.save(predictions,directory/'scalar_fit_full_predictions.pt')
                    row.update(metrics,artifact_directory=str(directory))
            (root/'split_indices.json').write_text(json.dumps(dict(train=list(range(1200)),validation=list(range(1200,1220)))))
            source_records = [dict(task=t) for t in ('a','b')]
            reference = dict(sources=source_records,calibration_indices=list(range(8)))
            entry = dict(config=config,source=str(root),replicate=0,dataset='mnist',width=1)
            supplied = (native,sources,cal,val,list(range(8)),source_records)
            settings = [ablation.conditions()[0], ablation.conditions()[1]]
            with patch.object(ablation,'read_reference',return_value=(reference,rows,variants,records)), \
                 patch.object(residual,'inputs',return_value=supplied), \
                 patch.object(ablation,'conditions',return_value=settings):
                ablation.run(entry,root/'output',root,torch.device('cpu'),check_only=True)
            complete=json.loads((root/'output/complete.json').read_text())
            self.assertTrue(complete['all_passed'])
            self.assertFalse(complete['source_training'])
            self.assertEqual(complete['rows'],9)
            self.assertEqual(complete['expected_rows'],9)
            protocol=json.loads((root/'output/protocol.json').read_text())
            self.assertFalse(set(protocol['holdout_indices']) & set(protocol['bn_indices']))
            checks=json.loads((root/'output/checks.json').read_text())
            self.assertTrue(checks['default_maps_reproduced'])

    def test_full_declared_cohort_summary_preserves_pairing_and_exports_plots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);entries=[]
            cohorts=[('mnist',1,5),('fashion_mnist',1,5),('cifar10',1,2),('cifar10',2,5),('cifar10',4,2)]
            for dataset,width,pairs in cohorts:
                for pair in range(pairs):
                    directory=root/f'{dataset}_{width}_{pair}';directory.mkdir()
                    entry=dict(dataset=dataset,width=width,replicate=pair,output=str(directory));entries.append(entry)
                    settings=ablation.conditions(dataset=='cifar10' and width==2)
                    rows=[];references=[]
                    def metrics(accuracy):
                        return dict(joint_accuracy=accuracy-.1,task_a_accuracy=accuracy,task_b_accuracy=accuracy,
                            mean_task_accuracy=accuracy,mean_invariance_error=1e-12,inference_flops=dict(total=1000),
                            tasks=dict(a=dict(supported=True),b=dict(supported=True)))
                    for depth in ablation.DEPTHS:
                        rows.append(dict(method='official_scalar',condition_id='unfitted',shared_blocks=depth,
                            fit_views=4,**metrics(.7+.01*pair)))
                        for setting in settings:
                            rows.append(dict(method='scalar_fit_full',condition_id=setting['id'],shared_blocks=depth,
                                fit_views=setting['fit_views'],**metrics(.8+.01*pair+.001*width+(.02 if setting['symmetrize'] else .01))))
                        references += [dict(method=method,shared_blocks=depth,**metrics(.8)) for method in ('ward_fit_full','regular_full')]
                    references += [dict(method=f'model_{task}',shared_blocks=None,**metrics(.9)) for task in ('a','b')]
                    diagnostics={}
                    for condition in ['unfitted']+[s['id'] for s in settings]:
                        values=[]
                        for interface in range(9):
                            def error(value):return dict(normalized_sse=value,observations=100,
                                tasks={t:dict(sse=value,energy=1.) for t in ('a','b')})
                            values.append(dict(interface=interface,fit=error(.2 if condition=='unfitted' else .1),
                                heldout=error(.3 if condition=='unfitted' else .2)))
                        diagnostics[condition]=values
                    for name,value in [('results',rows),('reference_rows',references),('reconstruction',diagnostics),
                        ('protocol',dict(entry=entry,sources=[])),('complete',dict(all_passed=True,check_only=False,test_evaluated=False))]:
                        (directory/f'{name}.json').write_text(json.dumps(value))
            manifest=root/'study.json';manifest.write_text(json.dumps(dict(entries=entries)))
            with patch.object(ablation,'read_reference'):
                ablation.summarize(manifest,root/'summary')
            summary=json.loads((root/'summary/summary.json').read_text())
            self.assertEqual(len(summary['rows']),657)
            mean=next(g for g in summary['groups'] if (g['dataset'],g['width'],g['shared_blocks'],g['condition_id'])==('mnist',1,2,'sym_1e-04'))
            self.assertEqual(mean['pairs'],5)
            self.assertAlmostEqual(mean['mean_task_accuracy']['mean'],.841)
            self.assertTrue((root/'summary/reconstruction_accuracy.pdf').exists())
            self.assertTrue((root/'summary/cifar10_width4_reconstruction_ridge.png').exists())


if __name__=='__main__':
    unittest.main()
