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


if __name__=='__main__':
    unittest.main()
