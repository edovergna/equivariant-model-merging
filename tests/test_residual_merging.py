"""Residual transport gates: native equivalence, addition, normalization and reload."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common.runtime import inference_flops, save_checkpoint
from common.zipit_reference import official, audit_resnet_transport
from experiments.mnist.orbit_merging import quotient_actions
from experiments.mnist.zipit import ZipMap
from experiments.mnist.residual import build_residual_model
from experiments.mnist.residual_merging import (
    ResidualPrefixMerge,
    ResidualBackboneMerge,
    backbone_checks,
    backbone_control_maps,
    backbone_equivariance,
    collect_backbone_statistics,
    TensorResidual,
    collect_statistics,
    control_maps,
    hidden_equivariance,
    inputs,
    make_maps,
    canonical_regular_map,
    regular_actions,
    regular_map_audit,
    scalar_norm,
    structural_checks,
    transport_conv,
    transport_norm,
    fit_scalar_maps,
    benchmark_maps,
    partition_duplicate_status,
    benchmark_model,
    benchmark_study,
    summarize_benchmark,
    summarize_matched,
    summarize_width,
    matched_depth_study,
    ResidualStagePrefixMerge,
    stage_prefix_checks,
    tensor_block_trace,
    component_reconstruction,
    localize_study,
    FixedAffineNorm,
    bn_evaluation_affine,
    transported_bn_affine,
    set_bn_evaluation_affine,
    correct_block6_bn1,
    normalization_study,
    recalibrate_downstream_norms,
    orbit_norm,
)
from experiments.mnist.zipit import recalibrate_batch_norm
from experiments.mnist.study import canonical_state
from experiments.mnist.run import symmetry_actions
from experiments.mnist.task_study import SourcePair


class ResidualMergingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        cls.native = [
            build_residual_model(dict(fields=[1, 2, 4], blocks_per_stage=[2] * 3))[0].eval()
            for _ in range(2)
        ]
        cls.sources = [TensorResidual(m).eval() for m in cls.native]
        cls.images = torch.randn(8, 1, 29, 29)

    def test_width_summary_balances_pairs_retention_cost_and_rejects_protocol_changes(self):
        from experiments.mnist.residual import load_config
        from experiments.mnist.run import checkpoint_sha256
        methods = ('official_scalar', 'scalar_fit_full', 'ward_fit_full', 'regular_full')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = dict(base_fields=[6, 12, 24], matched_replicates=[0, 1], cohorts=[])
            for width, pairs in ((1, [0, 1]), (2, [0, 1]), (2, [2])):
                config = load_config(Path('configs/cifar10/stage3_residual_c4.json'))
                config['training']['seeds'] = pairs
                config['architecture']['fields'] = [width * f for f in manifest['base_fields']]
                directories = []
                for pair in pairs:
                    directory = root / f'width{width}_pair{pair}'
                    directory.mkdir()
                    sources = []
                    for index, task in enumerate(('a', 'b')):
                        checkpoint = directory / f'{task}.pt'
                        seed = pair + index * 10000
                        torch.save(dict(architecture=dict(trainable_parameters=100 * width**2), seed=seed), checkpoint)
                        sources.append(dict(task=task, seed=seed, checkpoint=str(checkpoint), sha256=checkpoint_sha256(checkpoint)))
                    protocol = dict(config=config, replicate=pair, sources=sources, calibration_indices=[1, 2])
                    (directory / 'protocol.json').write_text(json.dumps(protocol))
                    (directory / 'complete.json').write_text(json.dumps(dict(all_passed=True, check_only=False,
                        test_evaluated=False, matched_matchers=True, all_depths=True)))
                    rows = []
                    for task, a, b in (('a', .9, 0.), ('b', 0., .94)):
                        rows.append(dict(method=f'model_{task}', shared_blocks=None, replicate=pair,
                            task_a_accuracy=a, task_b_accuracy=b, mean_task_accuracy=(a+b)/2,
                            joint_accuracy=(a+b)/2, mean_invariance_error=1e-13,
                            inference_flops=dict(total=1000 * width**2)))
                    for depth, condition in [(d, 'baseline') for d in range(1, 7)] + [(6, 'transported_full_downstream')]:
                        for method in methods:
                            accuracy = .8 + .01 * pair - ((.1 if width == 1 else .02) if method == 'regular_full' else 0.)
                            rows.append(dict(method=method, shared_blocks=depth, normalization_condition=condition,
                                replicate=pair, task_a_accuracy=accuracy, task_b_accuracy=accuracy,
                                mean_task_accuracy=accuracy, joint_accuracy=accuracy-.1, mean_invariance_error=1e-13,
                                inference_flops=dict(total=int((2000-100*depth)*width**2))))
                    (directory / 'results.json').write_text(json.dumps(rows))
                    directories.append(str(directory))
                manifest['cohorts'].append(dict(width=width, config=config, replicates=pairs, input_dirs=directories))
            path = root / 'study.json'; path.write_text(json.dumps(manifest))
            summarize_width(path, root / 'summary')
            summary = json.loads((root / 'summary/summary.json').read_text())
            self.assertEqual(summary['source_hashes_verified'], 10)
            self.assertEqual(len(summary['rows']), 150)
            matched = next(g for g in summary['groups'] if g['scope']=='matched' and g['width']==2
                           and g['method']=='regular_full' and g['shared_blocks']==4)
            pooled = next(g for g in summary['groups'] if g['scope']=='all_available' and g['width']==2
                          and g['method']=='regular_full' and g['shared_blocks']==4)
            self.assertEqual((matched['pairs'], pooled['pairs']), (2, 3))
            self.assertAlmostEqual(matched['retention_ratio']['mean'], .785/.92)
            self.assertAlmostEqual(matched['flops_savings_percent']['mean'], 20.)
            delta = next(g for g in summary['paired_deltas'] if g['scope']=='matched' and g['width']==2 and g['shared_blocks']==4)
            self.assertAlmostEqual(delta['mean'], -2.)
            self.assertTrue((root / 'summary/width_compression.pdf').exists())
            self.assertTrue((root / 'summary/capacity_gap.png').exists())
            self.assertIn('Model A', (root / 'summary/report.md').read_text())
            manifest['cohorts'][1]['config']['training']['epochs'] += 1
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'more than width'):
                summarize_width(path, root / 'bad_recipe')
            manifest['cohorts'][1]['config']['training']['epochs'] -= 1
            manifest['cohorts'].append(copy.deepcopy(manifest['cohorts'][0]))
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                summarize_width(path, root / 'duplicate')

    def test_scalar_fit_freezes_official_partition_and_improves_same_moment_objective(self):
        from common.reconstruction import fit_decoder
        torch.manual_seed(140)
        values = torch.randn(128, 8) @ torch.randn(8, 8)
        record = dict(sum=values.double().sum(0), product=values.double().T @ values.double(), count=len(values))
        functions, _ = official()
        from experiments.mnist.task_study import similarities
        m, u = functions["match_tensors_zipit"]({"cossim": similarities(record)[0]}, r=.5, a=.3, b=1.)
        original = ZipMap(m.clone(), u.clone(), {})
        fitted = fit_scalar_maps([record], [original])[0]
        torch.testing.assert_close(original.merge, m, atol=0, rtol=0)
        torch.testing.assert_close(original.unmerge, u, atol=0, rtol=0)
        raw = record["product"] / record["count"]
        rho = regular_actions(8).double()
        q = sum(a @ raw @ a.T for a in rho) / 4
        expected_m, expected_u, _ = fit_decoder(q, u, strength=1., ridge=1e-4)
        torch.testing.assert_close(fitted.merge, expected_m.float(), atol=0, rtol=0)
        torch.testing.assert_close(fitted.unmerge, expected_u.float(), atol=0, rtol=0)
        self.assertLessEqual(fitted.metadata["fitted_reconstruction_mse_ratio"],
                             fitted.metadata["baseline_reconstruction_mse_ratio"] + 1e-8)
        self.assertFalse(fitted.metadata["equivariance_guaranteed"])
        self.assertGreater(float((fitted.unmerge - u).abs().max()), 1e-4)
        torch.testing.assert_close(fitted.merge @ fitted.unmerge, torch.eye(4), atol=2e-6, rtol=2e-6)

    def test_benchmark_validation_test_freeze_and_cohort_aggregation(self):
        from experiments.mnist.residual import load_config
        from experiments.mnist.run import checkpoint_sha256
        config = load_config(Path("configs/cifar10/stage3_residual_c4.json"))
        config["training"].update(seeds=[0], threads=2, num_workers=0, batch_size=8)
        config["architecture"]["fields"] = [1, 2, 4]
        config["merging"].update(calibration_examples=8, recalibration_examples=8,
                                 probe_examples=2, samples_per_batch=64)
        torch.manual_seed(92)
        native = [build_residual_model(config["architecture"])[0].eval() for _ in range(2)]
        sources = [TensorResidual(model).eval() for model in native]
        data = TensorDataset(torch.randn(20,3,33,33), torch.arange(20)%10)
        loader = DataLoader(data, batch_size=8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_records = []
            for index, task in enumerate(("a", "b")):
                checkpoint = root / f"source_{task}.pt"
                save_checkpoint(checkpoint, native[index], {})
                source_records.append(dict(task=task,seed=index*10000,checkpoint=str(checkpoint.resolve()),
                                           sha256=checkpoint_sha256(checkpoint)))
            supplied = (native, sources, loader, loader, list(range(8)), source_records)
            with patch("experiments.mnist.residual_merging.inputs", return_value=supplied):
                benchmark_study(config, root, root/"validation", root, torch.device("cpu"))
                localize_study(config, root, root/"localize", root, torch.device("cpu"), root/"validation")
                normalization_study(config, root, root/"normalization", root, torch.device("cpu"), root/"localize")
                normalization_study(config, root, root/"downstream", root, torch.device("cpu"),
                                    root/"normalization", recalibrate_downstream=True)
                with patch("experiments.mnist.data.test_data", return_value=data):
                    benchmark_study(config, root, root/"test", root, torch.device("cpu"),
                                    evaluation_split="test", reference=root/"validation")
            corrected = json.loads((root/"normalization/complete.json").read_text())
            self.assertTrue(corrected["non_target_state_exact"])
            self.assertEqual(corrected["rows"],12)
            downstream = json.loads((root/"downstream/complete.json").read_text())
            self.assertTrue(downstream["downstream_statistics_only"])
            self.assertEqual(downstream["rows"],12)
            localized = json.loads((root/"localize/complete.json").read_text())
            self.assertTrue(localized["maps_frozen"])
            self.assertEqual(localized["rows"],26)
            for method in ("official_scalar","scalar_fit_full","regular_equal","regular_full"):
                actual = torch.load(root/f"localize/block6/{method}.pt",weights_only=True)["state_dict"]
                original = torch.load(root/f"validation/block6/{method}.pt",weights_only=True)["state_dict"]
                for key,value in original.items():
                    if key.startswith(("stem.","blocks.")):
                        torch.testing.assert_close(actual[key],value,atol=0,rtol=0)
            for depth in (1,2,6):
                before = torch.load(root/f"validation/block{depth}/maps.pt", weights_only=True)
                after = torch.load(root/f"test/block{depth}/maps.pt", weights_only=True)
                for method in before:
                    for a,b in zip(before[method],after[method]):
                        for key in ("merge","unmerge"):
                            torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
            complete = json.loads((root/"test/complete.json").read_text())
            self.assertTrue(complete["test_evaluated"])
            self.assertEqual(complete["rows"],14)
            summarize_benchmark(config,[root/"validation"],root/"summary")
            self.assertIn("ZipIt + reconstruction fit",(root/"summary/report.md").read_text())
            with self.assertRaisesRegex(ValueError,"Missing prescribed"):
                summarize_benchmark(config,[],root/"missing")
            with self.assertRaisesRegex(ValueError,"completed validation"):
                benchmark_study(config,root,root/"badtest",root,torch.device("cpu"),evaluation_split="test")

    def test_downstream_moments_use_eval_inputs_sequentially_and_freeze_affines(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.upstream = nn.BatchNorm2d(4)
                self.blocks = nn.ModuleList([nn.Identity() for _ in range(5)] + [nn.Module()])
                self.blocks[5].bn2 = orbit_norm(nn.BatchNorm2d(4))
                self.final_bn = nn.BatchNorm2d(4)
            def forward(self, images):
                x = self.upstream(images)
                return self.final_bn(self.blocks[5].bn2(x).relu())
        model = Toy().eval()
        images = torch.arange(5*4*3*3).float().reshape(5,4,3,3)/50 + 2
        loader = DataLoader(TensorDataset(images, torch.zeros(5)), batch_size=2)
        before = {key: value.clone() for key,value in model.state_dict().items()}
        with torch.no_grad():
            x = model.upstream(images)
            expected_mean = x.double().mean()
            # Four rotations repeat the same complete set of scalar values.
            expected_var = x.double().var(unbiased=False)* (4*x.numel())/(4*x.numel()-1)
        report = recalibrate_downstream_norms(model,loader,torch.device("cpu"),5)
        bank = model.blocks[5].bn2.banks['4']
        torch.testing.assert_close(bank.running_mean,expected_mean.float().reshape(1))
        torch.testing.assert_close(bank.running_var,expected_var.float().reshape(1))
        with torch.no_grad():
            final_inputs = model.blocks[5].bn2(model.upstream(images)).relu().double()
        count = final_inputs.numel()//4*4
        torch.testing.assert_close(model.final_bn.running_mean,final_inputs.mean((0,2,3)).float())
        torch.testing.assert_close(model.final_bn.running_var,
            (final_inputs.var((0,2,3),unbiased=False)*count/(count-1)).float())
        for key,value in model.state_dict().items():
            if not (key.startswith(('blocks.5.bn2.','final_bn.')) and key.endswith(
                    ('.running_mean','.running_var','.num_batches_tracked'))):
                torch.testing.assert_close(value,before[key],atol=0,rtol=0)
        self.assertTrue(all(not m.training for m in model.modules()))
        self.assertEqual(report['final_bn']['examples'],5)
        self.assertEqual(report['final_bn']['banks']['']['forward_calls'],12)
        with self.assertRaisesRegex(ValueError,"found 5"):
            recalibrate_downstream_norms(model,loader,torch.device("cpu"),6)

    def test_matched_ward_uses_identical_fit_and_its_own_mean_normalization(self):
        from experiments.mnist.orbit_merging import scalar_ward
        from experiments.mnist.task_study import similarities
        torch.manual_seed(190)
        values=torch.randn(80,8).double() @ torch.randn(8,8).double()
        record=dict(sum=values.sum(0),product=values.T@values,count=80)
        settings=dict(alpha=.3,beta=1.,relative_ridge=1e-4)
        variants,actions=benchmark_maps([record],settings,matched=True)
        expected=scalar_ward(similarities(record)[0],4)
        torch.testing.assert_close(variants['ward_equal'][0].merge,expected.merge,atol=0,rtol=0)
        fitted=fit_scalar_maps([record],[expected],1e-4,partition_name='unconstrained scalar Ward')[0]
        torch.testing.assert_close(variants['ward_fit_full'][0].merge,fitted.merge,atol=0,rtol=0)
        torch.testing.assert_close(variants['ward_fit_full'][0].unmerge,fitted.unmerge,atol=0,rtol=0)
        rho=regular_actions(8).double()
        raw=record['product']/80
        q=sum(g@raw@g.T for g in rho)/4
        from common.reconstruction import fit_decoder
        m,u,_=fit_decoder(q,variants['regular_equal'][0].unmerge,ridge=1e-4)
        torch.testing.assert_close(variants['regular_full'][0].merge,m.float(),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(variants['regular_full'][0].unmerge,u.float(),atol=1e-6,rtol=1e-6)
        # Distinct mean anchors must produce different BN coefficients. This
        # catches accidentally using the official partition for Ward fitting.
        maps=backbone_control_maps(self.sources[0])
        ward_maps=copy.deepcopy(maps)
        u0=torch.zeros(8,4)
        u0[torch.arange(8),torch.arange(8)//2]=1
        ward_maps[0]=ZipMap((u0/u0.sum(0)).T,u0,{})
        sources=copy.deepcopy(self.sources)
        with torch.no_grad():
            sources[0].blocks[0].bn1.banks['4'].weight.fill_(2)
            sources[1].blocks[0].bn1.banks['4'].weight.fill_(5)
        variant=dict(official_scalar=maps,ward_equal=ward_maps,ward_fit_full=ward_maps)
        model=benchmark_model(sources,variant,'ward_fit_full',6,None)
        torch.testing.assert_close(model.blocks[0].bn1.weight,torch.tensor([2.,2.,5.,5.]))
        self.assertIsInstance(model.blocks[0].bn1,nn.BatchNorm2d)
        self.assertFalse(hasattr(model,'stream_actions'))

    def test_matched_comparison_all_depths_and_paired_cohort_summary(self):
        from experiments.mnist.residual import load_config
        from experiments.mnist.run import checkpoint_sha256
        config=load_config(Path('configs/mnist/stage2_residual_mnist_c4.json'))
        config['training'].update(seeds=[0],threads=2,num_workers=0,batch_size=8)
        config['architecture']['fields']=[1,2,4]
        config['merging'].update(calibration_examples=8,recalibration_examples=8,
                                 probe_examples=2,samples_per_batch=64)
        torch.manual_seed(191)
        native=[build_residual_model(config['architecture'])[0].eval() for _ in range(2)]
        sources=[TensorResidual(m).eval() for m in native]
        data=TensorDataset(torch.randn(20,1,29,29),torch.arange(20)%10)
        loader=DataLoader(data,batch_size=8)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            records=[]
            for i,t in enumerate(('a','b')):
                path=root/f'source_{t}.pt'
                save_checkpoint(path,native[i],{})
                records.append(dict(task=t,seed=i*10000,checkpoint=str(path),sha256=checkpoint_sha256(path)))
            supplied=(native,sources,loader,loader,list(range(8)),records)
            with patch('experiments.mnist.residual_merging.inputs',return_value=supplied):
                benchmark_study(config,root,root/'matched',root,torch.device('cpu'),matched=True)
            rows=json.loads((root/'matched/results.json').read_text())
            self.assertEqual(len(rows),18)
            self.assertEqual(sum(r['method']=='ward_fit_full' for r in rows),4)
            original=torch.load(root/'matched/block6/maps.pt',weights_only=True)
            for depth,select in ((1,(0,3)),(2,(0,3,4))):
                partial=torch.load(root/f'matched/block{depth}/maps.pt',weights_only=True)
                for method in original:
                    for j,index in enumerate(select):
                        if depth==1 and j==0: continue
                        for key in ('merge','unmerge'):
                            torch.testing.assert_close(partial[method][j][key],original[method][index][key],atol=0,rtol=0)
            for method in ('official_scalar','scalar_fit_full','ward_fit_full','regular_full'):
                base=torch.load(root/f'matched/block6/{method}.pt',weights_only=True)['state_dict']
                corrected=torch.load(root/f'matched/block6/transported_full_downstream/{method}.pt',weights_only=True)['state_dict']
                for key,value in corrected.items():
                    allowed=key.startswith('blocks.5.bn1.') or (key.startswith(('blocks.5.bn2.','final_bn.')) and
                        key.endswith(('.running_mean','.running_var','.num_batches_tracked')))
                    if not allowed: torch.testing.assert_close(value,base[key],atol=0,rtol=0)
            summarize_matched(config,[root/'matched'],root/'summary',[0])
            summary=json.loads((root/'summary/summary.json').read_text())
            self.assertEqual(len(summary['paired_deltas']),12)
            self.assertEqual(len(summary['groups']),24)
            self.assertIn('Unconstrained Ward',(root/'summary/report.md').read_text())
            with patch('experiments.mnist.residual_merging.inputs',return_value=supplied):
                matched_depth_study(config,root,root/'depths',root,torch.device('cpu'),root/'matched')
            extended=json.loads((root/'depths/results.json').read_text())
            self.assertEqual(len(extended),30)
            self.assertEqual(sum(r.get('reused_reference',False) for r in extended),18)
            original_rows=json.loads((root/'matched/results.json').read_text())
            self.assertEqual([{k:v for k,v in r.items() if k!='reused_reference'} for r in extended[:18]],original_rows)
            original_maps=torch.load(root/'matched/block6/maps.pt',weights_only=True)
            frozen_maps=torch.load(root/'depths/frozen_maps.pt',weights_only=True)
            for method in original_maps:
                for a,b in zip(original_maps[method],frozen_maps[method]):
                    for key in ('merge','unmerge'):
                        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
            anchors=json.loads((root/'depths/anchor_checks.json').read_text())
            self.assertEqual(len(anchors),4)
            summarize_matched(config,[root/'depths'],root/'depth_summary',[0],extended=True)
            summary=json.loads((root/'depth_summary/summary.json').read_text())
            self.assertEqual(len(summary['groups']),42)
            self.assertEqual(len(summary['paired_deltas']),21)
            with self.assertRaisesRegex(ValueError,'Incomplete, duplicate'):
                summarize_matched(config,[root/'matched'],root/'bad_depth_summary',[0],extended=True)
            with self.assertRaisesRegex(ValueError,'Missing declared'):
                summarize_matched(config,[],root/'missing',[0])
            with self.assertRaisesRegex(ValueError,'Incomplete, duplicate'):
                summarize_matched(config,[root/'matched']*2,root/'duplicate',[0])

    def test_prototype_merges_preserve_embeddings_and_use_one_shared_full_head(self):
        from experiments.mnist.residual import load_config,CIFAR_CLASSES,CLIP_COMMIT
        from experiments.mnist.run import checkpoint_sha256
        torch.manual_seed(447)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            vectors=torch.nn.functional.normalize(torch.randn(10,512),dim=-1)
            bank=root/'bank.pt'
            torch.save(dict(vectors=vectors,class_names=list(CIFAR_CLASSES),model_name='ViT-B/32',clip_commit=CLIP_COMMIT),bank)
            config=load_config(Path('configs/cifar10/stage3_residual_c4.json'))
            config['training'].update(seeds=[0],threads=2,num_workers=0,batch_size=8)
            config['architecture'].update(fields=[1,2,4],readout=dict(kind='clip_text',dimension=512,
                prototype_bank=str(bank),prototype_sha256=checkpoint_sha256(bank),logit_scale=100.))
            config['merging'].update(calibration_examples=8,recalibration_examples=8,probe_examples=2,samples_per_batch=64)
            native=[build_residual_model(config['architecture'],task=task)[0].eval() for task in ('a','b')]
            sources=[TensorResidual(model).eval() for model in native]
            images=torch.randn(3,3,33,33)
            maps=backbone_control_maps(sources[0],True)
            model=ResidualBackboneMerge(sources,maps,[quotient_actions(m.unmerge,'C4') for m in maps]).eval()
            self.assertEqual(len(model.heads),1)
            self.assertEqual(model.heads[0].out_features,512)
            with torch.no_grad():
                embedding=(sources[0].encode_images(images)+sources[1].encode_images(images))/2
                expected=100*torch.nn.functional.normalize(embedding,dim=-1)@vectors.T
                torch.testing.assert_close(model(images),expected,atol=3e-5,rtol=3e-4)
                torch.testing.assert_close(model(images,'b'),expected[:,5:],atol=3e-5,rtol=3e-4)
            data=TensorDataset(torch.randn(20,3,33,33),torch.arange(20)%10)
            loader=DataLoader(data,batch_size=8)
            records=[]
            for i,task in enumerate(('a','b')):
                path=root/f'source_{task}.pt';save_checkpoint(path,native[i],{})
                records.append(dict(task=task,seed=i*10000,checkpoint=str(path),sha256=checkpoint_sha256(path)))
            supplied=(native,sources,loader,loader,list(range(8)),records)
            with patch('experiments.mnist.residual_merging.inputs',return_value=supplied):
                benchmark_study(config,root,root/'merges',root,torch.device('cpu'),matched=True,all_depths=True)
            rows=json.loads((root/'merges/results.json').read_text())
            self.assertEqual(len(rows),30)
            for row in rows:
                if row['method'].startswith('model_') or row['shared_blocks']==6:
                    self.assertEqual(row['joint_score_rule'],'shared_prototype_cosine')
                    self.assertEqual(row['joint_accuracy'],row['raw_joint_accuracy'])
                else:self.assertEqual(row['joint_score_rule'],'task_softmax')
                if row['shared_blocks'] is None:self.assertEqual(row['supported_tasks'],['a','b'])
            summarize_matched(config,[root/'merges'],root/'summary',[0],extended=True)
            for line in (root/'summary/report.md').read_text().splitlines():
                if line.startswith(('| Model A |','| Model B |')):self.assertNotIn('*',line)
            self.assertTrue((root/'merges/unmerged_shared_embedding_metrics.json').exists())
            for method in ('official_scalar','scalar_fit_full','ward_fit_full','regular_full'):
                state=torch.load(root/f'merges/block6/{method}.pt',weights_only=True)['state_dict']
                self.assertEqual(len([k for k in state if k.startswith('heads.') and k.endswith('weight')]),1)
                self.assertFalse(any(k.startswith(('sources.','suffixes.')) for k in state))

    def test_official_duplicate_failure_on_zero_fields_is_reported_separately(self):
        from experiments.mnist.task_study import automatic_duplicate_audit
        from experiments.mnist.orbit_merging import scalar_ward
        # One active regular field, one identically zero field. Perfect copy
        # recovery is available, but greedy reuse can spend width on zeros.
        q=torch.block_diag(.8*torch.ones(4,4)+.2*torch.eye(4),torch.zeros(4,4)).double()
        record=dict(sum=torch.zeros(16).double(),product=100*q.repeat(2,2),count=100)
        fixtures=dict(official=automatic_duplicate_audit([record],.3,[1.]),
            scalar_ward=automatic_duplicate_audit([record],0,[None],matching=scalar_ward))
        status=partition_duplicate_status(fixtures,'official_scalar')
        self.assertFalse(status['mean_copy_recovery_passed'])
        self.assertEqual(status['failed_fixtures'],2)
        self.assertTrue(partition_duplicate_status(fixtures,'ward_fit_full')['mean_copy_recovery_passed'])
        self.assertEqual(partition_duplicate_status(fixtures,'scalar_fit_full'),status)

    def test_bn_affine_corrections_preserve_moments_and_group_action(self):
        from experiments.mnist.orbit_merging import fit_equivariant_decoder
        torch.manual_seed(20261108)
        banks = [nn.BatchNorm2d(4).eval() for _ in range(2)]
        with torch.no_grad():
            for i, bank in enumerate(banks):
                bank.weight.fill_(.7+.7*i)
                bank.bias.fill_(-.3+.5*i)
                bank.running_mean.fill_(.2-i)
                bank.running_var.fill_(.4+1.7*i)
        values = torch.randn(64,8).double() @ torch.randn(8,8).double()
        record = dict(sum=values.sum(0), product=values.T@values, count=64)
        reference = control_maps(4,interfaces=1)[0]
        fitted = fit_equivariant_decoder(record,reference,"C4",1.,1e-4)
        actions = regular_actions(4)
        matrix,bias,audit = transported_bn_affine(banks,fitted,actions)
        source_a,source_b = zip(*(bn_evaluation_affine(bank) for bank in banks))
        m,u=fitted.merge.double(),fitted.unmerge.double()
        torch.testing.assert_close(matrix.double(),(m*torch.cat(source_a)[None,:])@u,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(bias.double(),m@torch.cat(source_b),atol=2e-6,rtol=2e-6)
        full=FixedAffineNorm(matrix,bias).eval()
        current=orbit_norm(nn.BatchNorm2d(4)).eval()
        with torch.no_grad():
            current.banks['4'].running_mean.fill_(.8)
            current.banks['4'].running_var.fill_(1.7)
        before={k:v.clone() for k,v in current.state_dict().items()}
        set_bn_evaluation_affine(current,matrix.diag(),bias)
        for key,value in before.items():
            if not key.endswith(('.weight','.bias')):
                torch.testing.assert_close(current.state_dict()[key],value,atol=0,rtol=0)
        image=torch.randn(3,4,9,9)
        with torch.no_grad():
            torch.testing.assert_close(current(image),torch.einsum('c,bchw->bchw',matrix.diag(),image)+bias[None,:,None,None])
            torch.testing.assert_close(full(image),torch.einsum('ij,bjhw->bihw',matrix,image)+bias[None,:,None,None])
            for action in actions:
                for model in (current,full):
                    torch.testing.assert_close(model(torch.einsum('ij,bjhw->bihw',action,image)),
                                               torch.einsum('ij,bjhw->bihw',action,model(image)),atol=2e-5,rtol=2e-5)
        # Mean/copy supports yield diagonal transport, including unequal cluster sizes.
        u0=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.],[1.,0.],[0.,1.],[0.,1.],[0.,1.]])
        mapping=ZipMap((u0/u0.sum(0)).T,u0,{})
        diagonal,offset,_=transported_bn_affine(banks,mapping)
        torch.testing.assert_close(diagonal,torch.diag(diagonal.diag()),atol=0,rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'affine.pt'
            save_checkpoint(checkpoint,full,{})
            restored=FixedAffineNorm(torch.zeros_like(matrix),torch.zeros_like(bias))
            restored.load_state_dict(torch.load(checkpoint,weights_only=True)['state_dict'],strict=True)
            torch.testing.assert_close(restored(image),full(image),atol=0,rtol=0)

    def test_bn_interventions_recover_uncompressed_and_duplicate_sources(self):
        sources=copy.deepcopy(self.sources)
        with torch.no_grad():
            for index,source in enumerate(sources):
                bank=source.blocks[5].bn1.banks['4']
                bank.weight.fill_(.7+index)
                bank.bias.fill_(.2-index)
                bank.running_mean.fill_(.4-index)
                bank.running_var.fill_(.3+index)
        for pair,uncompressed in ((sources,True),([sources[0],sources[0]],False)):
            maps=backbone_control_maps(pair[0],uncompressed)
            actions=[quotient_actions(m.unmerge,'C4') for m in maps]
            for mode in ('transported_diagonal','transported_full'):
                model=ResidualBackboneMerge(pair,maps,actions).eval()
                state={k:v.clone() for k,v in model.state_dict().items()}
                correct_block6_bn1(model,pair,maps[2],mode,actions[2])
                for key,value in state.items():
                    if not key.startswith('blocks.5.bn1.'):
                        torch.testing.assert_close(model.state_dict()[key],value,atol=0,rtol=0)
                with torch.no_grad():
                    for _,action in symmetry_actions('C4'):
                        torch.testing.assert_close(model(action(self.images[:2])),torch.cat([s(action(self.images[:2])) for s in pair],1),atol=5e-5,rtol=5e-4)

    def test_stage_prefixes_recover_sources_at_projection_boundaries_and_final_norm(self):
        checks = stage_prefix_checks(self.sources,self.images[:2])
        self.assertEqual(len(checks),15)
        self.assertTrue(all(checks.values()))
        maps=backbone_control_maps(self.sources[0],True)
        actions=[quotient_actions(m.unmerge,"C4") for m in maps]
        model=ResidualStagePrefixMerge(self.sources,maps,6,actions).eval()
        self.assertFalse(hasattr(model,"final_bn"))
        self.assertTrue(all(len(tail.blocks)==0 for tail in model.suffixes))
        loader=DataLoader(TensorDataset(self.images,torch.arange(8)%5),batch_size=4)
        diagnostic=component_reconstruction(model,self.sources,maps,loader,torch.device("cpu"),8)
        self.assertEqual(len(diagnostic["rows"]),55)
        for row in diagnostic["rows"]:
            self.assertLess(row["propagated_reconstruction_mse_ratio"],1e-10)
            self.assertLess(row["single_block_reconstruction_mse_ratio"],1e-10)
            self.assertLess(row["map_only_reconstruction_mse_ratio"],1e-10)
        with torch.no_grad():
            block=self.sources[0].blocks[2]
            value=torch.randn(2,block.conv1.in_channels,29,29)
            trace=tensor_block_trace(block,value)
            torch.testing.assert_close(trace["output"],block(value),atol=0,rtol=0)
            torch.testing.assert_close(trace["skip"],block.shortcut(trace["preactivation"]),atol=0,rtol=0)

    def test_rgb_scalar_and_regular_fits_share_transport_and_norm_initializers(self):
        native = [build_residual_model(dict(fields=[1, 2, 4], blocks_per_stage=[2]*3,
                  input_channels=3, input_size=33))[0].eval() for _ in range(2)]
        sources = [TensorResidual(model).eval() for model in native]
        images = torch.randn(8, 3, 33, 33)
        checks = backbone_checks(native, sources, images[:2])
        self.assertTrue(checks["uncompressed_passed"])
        self.assertTrue(structural_checks(native, sources, images[:2], max_blocks=2)["uncompressed_2_passed"])
        loader = DataLoader(TensorDataset(images, torch.arange(8)%5), batch_size=4)
        full = collect_backbone_statistics(sources, loader, torch.device("cpu"), 8, 64)
        variants, actions = benchmark_maps(full, dict(alpha=.3, beta=1., relative_ridge=1e-4))
        for depth, selected in ((1, (0,3)), (2, (0,3,4)), (6, tuple(range(9)))):
            subset = {method: [maps[i] for i in selected] for method, maps in variants.items()}
            assigned = [actions[i] for i in selected]
            ordinary = benchmark_model(sources, subset, "official_scalar", depth, assigned)
            fitted = benchmark_model(sources, subset, "scalar_fit_full", depth, assigned)
            equal_bn = [m for m in ordinary.modules() if isinstance(m, nn.BatchNorm2d)]
            fitted_bn = [m for m in fitted.modules() if isinstance(m, nn.BatchNorm2d)]
            self.assertFalse(hasattr(fitted, "stream_actions"))
            self.assertEqual(len(equal_bn), len(fitted_bn))
            for a,b in zip(equal_bn, fitted_bn):
                torch.testing.assert_close(a.weight, b.weight, atol=0, rtol=0)
                torch.testing.assert_close(a.bias, b.bias, atol=0, rtol=0)
            structured = benchmark_model(sources, subset, "regular_full", depth, assigned)
            recalibrate_batch_norm(structured, loader, torch.device("cpu"), 8)
            structured.eval()
            fitted.eval()
            with torch.inference_mode():
                self.assertEqual(fitted(images[:2]).shape, (2,10))
                reference = structured(images[:2])
                for g in range(4):
                    torch.testing.assert_close(structured(torch.rot90(images[:2],g,(-2,-1))), reference,
                                               atol=5e-5, rtol=5e-4)
                self.assertEqual(inference_flops(ordinary.eval(), images[:1])["total"],
                                 inference_flops(fitted, images[:1])["total"])
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory)/"fitted.pt"
                save_checkpoint(checkpoint, fitted, {})
                restored = benchmark_model(sources, subset, "scalar_fit_full", depth, assigned)
                restored.load_state_dict(torch.load(checkpoint, weights_only=True)["state_dict"], strict=True)
                restored.eval()
                with torch.no_grad():
                    torch.testing.assert_close(restored(images[:2]), fitted(images[:2]))

    def test_nonzero_pair_loads_correct_endpoints_and_rejects_mislabeled_seed(self):
        training = dict(seeds=[0, 3], split_seed=47, batch_size=2, num_workers=0)
        architecture = dict(fields=[1, 2, 4], blocks_per_stage=[2] * 3)
        config = dict(training=training, architecture=architecture,
                      merging=dict(recalibration_examples=8))
        dataset = TensorDataset(self.images, torch.arange(8) % 2 * 5)
        dataset.targets = dataset.tensors[1]
        split = dict(train=list(range(8)), validation=[])
        train = SimpleNamespace(dataset=dataset)
        _, metadata = build_residual_model(architecture)
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            (source / "split_indices.json").write_text(json.dumps(split))
            for index, task in enumerate(("a", "b")):
                directory = source / f"endpoints/eq/task_{task}/seed_3"
                directory.mkdir(parents=True)
                (directory / "complete.json").write_text('{}')
                torch.save(dict(config=training, task=task, family="eq", replicate=3,
                                model_seed=3 + 10000 * index, architecture=metadata,
                                state_dict=canonical_state(self.native[index]), epoch=1),
                           directory / "best.pt")
            with patch("experiments.mnist.residual_merging.training_data",
                       return_value=(train, dataset, split)):
                native, _, _, _, indices, records = inputs(
                    config, source, source, torch.device("cpu"), replicate=3)
                self.assertEqual([r["seed"] for r in records], [3, 10003])
                self.assertEqual(set(indices), set(range(8)))
                with torch.no_grad():
                    for expected, loaded in zip(self.native, native):
                        torch.testing.assert_close(loaded(self.images), expected(self.images))
                checkpoint = source / "endpoints/eq/task_b/seed_3/best.pt"
                payload = torch.load(checkpoint, weights_only=True)
                payload["model_seed"] = 10000
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, "replicate differs"):
                    inputs(config, source, source, torch.device("cpu"), replicate=3)

    def test_full_native_export_and_all_uncompressed_duplicate_paths(self):
        checks = structural_checks(self.native, self.sources, self.images[:2], max_blocks=2)
        self.assertTrue(all(v for k, v in checks.items() if k.endswith("passed")))
        self.assertTrue(checks["uncompressed_2_passed"])

    def test_full_backbone_recovers_sources_and_preserves_preactivated_projections(self):
        checks = backbone_checks(self.native,self.sources,self.images[:2])
        self.assertTrue(checks["uncompressed_passed"])
        self.assertTrue(checks["oracle_duplicate_source_0_passed"])
        self.assertTrue(checks["oracle_duplicate_source_1_passed"])
        maps = backbone_control_maps(self.sources[0])
        actions = [quotient_actions(m.unmerge,"C4") for m in maps]
        model = ResidualBackboneMerge(self.sources,maps,actions).eval()
        self.assertFalse(hasattr(model,"suffixes"))
        self.assertFalse(hasattr(model,"sources"))
        self.assertEqual(len(model.blocks),6)
        self.assertEqual(sum(isinstance(m,nn.Conv2d) for m in model.modules()),15)
        with torch.no_grad():
            for index,size in ((2,29),(4,15)):
                block = model.blocks[index]
                self.assertTrue(block.preactivated_skip)
                block.conv2.weight.zero_()
                value = torch.randn(2,block.conv1.in_channels,size,size)
                normalized = block.relu1(block.bn1(value))
                expected = block.shortcut(normalized)
                torch.testing.assert_close(block(value),expected)
                self.assertGreater(float((expected-block.shortcut(value)).abs().max()),1e-4)
                self.assertEqual(expected.shape[-1],(size+1)//2)

    def test_full_statistics_preserve_first_stage_and_fix_all_six_hidden_sites(self):
        loader = DataLoader(TensorDataset(self.images,torch.arange(8)%5),batch_size=4)
        records = {}
        for location in ("input","output"):
            prior = collect_statistics(self.sources,loader,torch.device("cpu"),8,64,location,2)
            full = collect_backbone_statistics(self.sources,loader,torch.device("cpu"),8,64,location)
            self.assertEqual(len(full),9)
            self.assertEqual([len(r['sum']) for r in full],[8,16,32,8,8,16,16,32,32])
            for current,old in ((0,0),(3,1),(4,2)):
                self.assertEqual(full[current]['count'],prior[old]['count'])
                for key in ('sum','product'):
                    torch.testing.assert_close(full[current][key],prior[old][key],atol=0,rtol=0)
            records[location]=full
        for i in range(3,9):
            for key in ('sum','product'):
                torch.testing.assert_close(records['input'][i][key],records['output'][i][key],atol=0,rtol=0)

    def test_full_fitted_backbone_head_invariance_checkpoint_and_flops(self):
        loader = DataLoader(TensorDataset(self.images,torch.arange(8)%5),batch_size=4)
        records = collect_backbone_statistics(self.sources,loader,torch.device("cpu"),8,64)
        for regular_only in (False,True):
            variants,actions=make_maps(records,dict(alpha=.3,beta=1.,relative_ridge=1e-4),regular_only)
            for method in ('equal_mean','fit_half','fit_full'):
                model=ResidualBackboneMerge(self.sources,variants[method],actions,variants['equal_mean'])
                recalibrate_batch_norm(model,loader,torch.device('cpu'),8)
                model.eval()
                with torch.inference_mode():
                    expected=model(self.images[:2])
                    for _,action in symmetry_actions('C4'):
                        torch.testing.assert_close(model(action(self.images[:2])),expected,atol=5e-5,rtol=5e-4)
                    self.assertLess(backbone_equivariance(model,self.images[:2])['relative_rms'],2e-5)
                    for head in model.heads:
                        for action in actions[2]:
                            torch.testing.assert_close(head.weight@action,head.weight,atol=2e-6,rtol=0)
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint=Path(directory)/'full.pt'
                    save_checkpoint(checkpoint,model,{})
                    restored=ResidualBackboneMerge(self.sources,variants[method],actions,variants['equal_mean'])
                    restored.load_state_dict(torch.load(checkpoint,weights_only=True)['state_dict'],strict=True)
                    restored.eval()
                    with torch.inference_mode():torch.testing.assert_close(restored(self.images[:2]),expected)
        maps=backbone_control_maps(self.sources[0])
        actions=[quotient_actions(m.unmerge,'C4') for m in maps]
        model=ResidualBackboneMerge(self.sources,maps,actions).eval()
        actual=inference_flops(model,self.images[:1])['total']
        source=inference_flops(SourcePair(copy.deepcopy(self.sources)).eval(),self.images[:1])
        # One copy of all learned convolutions, four literal identity skip maps,
        # and two heads expanded from 4 invariant fields to 16 scalar coordinates.
        expected=source['by_operator']['aten.convolution']//2
        expected+=2*4*4*29*29*2+8*8*15*15*2+16*16*8*8*2
        expected+=2*5*16*2
        self.assertEqual(actual,expected)

    def test_stage_statistics_extend_input_interfaces_and_keep_both_hidden_sites_fixed(self):
        loader = DataLoader(TensorDataset(self.images, torch.arange(8) % 5), batch_size=4)
        old = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64)
        before = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64, blocks=2)
        after = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64, "output", 2)
        self.assertEqual(len(before), 3)
        for i in range(2):
            self.assertEqual(old[i]["count"], before[i]["count"])
            for key in ("sum", "product"):
                torch.testing.assert_close(old[i][key], before[i][key], atol=0, rtol=0)
        self.assertFalse(torch.equal(before[0]["product"], after[0]["product"]))
        for i in (1, 2):
            self.assertEqual(before[i]["count"], after[i]["count"])
            for key in ("sum", "product"):
                torch.testing.assert_close(before[i][key], after[i][key], atol=0, rtol=0)
        observed = []
        handle = self.sources[0].blocks[2].relu1.register_forward_hook(
            lambda _m, _i, output: observed.append(output.detach().clone()))
        with torch.inference_mode():
            self.sources[0](self.images[:4])
            value = self.sources[0].stem(self.images[:4] * self.sources[0].mask)
            for block in self.sources[0].blocks[:2]:
                value = block(value)
            expected = self.sources[0].blocks[2].relu1(self.sources[0].blocks[2].bn1(value))
            torch.testing.assert_close(observed[0], expected, atol=0, rtol=0)
        handle.remove()

    def test_full_stage_fits_preserve_symmetry_and_decode_before_retained_projection(self):
        loader = DataLoader(TensorDataset(self.images, torch.arange(8) % 5), batch_size=4)
        records = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64, blocks=2)
        variants, actions = make_maps(records, dict(alpha=.3, beta=1., relative_ridge=1e-4), regular_only=True)
        for method in ("equal_mean", "fit_half", "fit_full"):
            maps = variants[method]
            for mapping in maps:
                self.assertEqual(regular_map_audit(mapping)["output_fields"], 1)
            model = ResidualPrefixMerge(self.sources, maps, 2, actions, variants["equal_mean"])
            self.assertEqual(len(model.extra_blocks), 1)
            for suffix in model.suffixes:
                self.assertEqual(len(suffix.blocks), 4)
                self.assertTrue(suffix.blocks[0].preactivated_skip)
                self.assertFalse(hasattr(suffix, "stem"))
            recalibrate_batch_norm(model, loader, torch.device("cpu"), 8)
            model.eval()
            observed = []
            handle = model.suffixes[0].blocks[0].bn1.register_forward_pre_hook(
                lambda _m, args: observed.append(args[0].detach().clone()))
            with torch.inference_mode():
                expected = model(self.images[:2])
                torch.testing.assert_close(observed[0], model.suffixes[0].decoder(model.shared_features(self.images[:2])))
                self.assertLess(hidden_equivariance(model, self.images[:2])["relative_rms"], 2e-5)
                for g in range(4):
                    torch.testing.assert_close(model(torch.rot90(self.images[:2], g, (-2, -1))), expected,
                                               atol=5e-5, rtol=5e-4)
            handle.remove()
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "stage1.pt"
                save_checkpoint(checkpoint, model, {})
                restored = ResidualPrefixMerge(self.sources, maps, 2, actions, variants["equal_mean"])
                restored.load_state_dict(torch.load(checkpoint, weights_only=True)["state_dict"], strict=True)
                restored.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(restored(self.images[:2]), expected)
        with self.assertRaisesRegex(ValueError, "two identity"):
            ResidualPrefixMerge(self.sources, maps, 3, actions)

    def test_export_preserves_training_normalization_axes_and_projection_order(self):
        native, _ = build_residual_model(dict(fields=[1, 2, 4], blocks_per_stage=[2] * 3))
        native.load_state_dict(canonical_state(self.native[0]), strict=True)
        exported = copy.deepcopy(self.sources[0])
        native.train()
        exported.train()
        with torch.no_grad():
            torch.testing.assert_close(
                native(self.images), exported(self.images), atol=5e-5, rtol=5e-4
            )
            native.eval()
            exported.eval()
            torch.testing.assert_close(
                native(self.images), exported(self.images), atol=5e-5, rtol=5e-4
            )

    def test_transported_skip_respects_literal_scalar_coefficients(self):
        maps = control_maps(4)
        maps[0].merge.mul_(0.9)
        model = ResidualPrefixMerge(self.sources, maps).eval()
        with torch.no_grad():
            model.block.conv2.weight.zero_()
            value = torch.randn(2, 4, 29, 29)
            torch.testing.assert_close(model.block(value), 0.9 * value)
        torch.testing.assert_close(model.block.shortcut.matrix, 0.9 * torch.eye(4))

    def test_handlers_match_pinned_official_weight_and_bn_arithmetic(self):
        functions, _ = official()
        maps = control_maps(4)
        m, u = maps[0].merge, maps[0].unmerge
        convs = [s.blocks[0].conv1 for s in self.sources]
        combined = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        with torch.no_grad():
            combined.weight.zero_()
            for index, conv in enumerate(convs):
                combined.weight[index * 4 : (index + 1) * 4, index * 4 : (index + 1) * 4] = (
                    conv.weight
                )
        handler = SimpleNamespace(merge=m, unmerge=u)
        functions["handle_conv2d"](handler, True, None, combined)
        functions["handle_conv2d"](handler, False, None, combined)
        actual = transport_conv(convs, m, u)
        torch.testing.assert_close(actual.weight, combined.weight)
        banks = [scalar_norm(s.blocks[0].bn1) for s in self.sources]
        joined = nn.BatchNorm2d(8)
        with torch.no_grad():
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(joined, name).copy_(torch.cat([getattr(b, name) for b in banks]))
        handler.graph = SimpleNamespace(succs=lambda _node: [])
        functions["handle_batchnorm2d"](handler, True, None, joined)
        actual = transport_norm(banks, m, None)
        for name in ("weight", "bias", "running_mean", "running_var"):
            torch.testing.assert_close(getattr(actual, name), getattr(joined, name))

    def test_complete_official_resnet_graph_matches_our_transport(self):
        result = audit_resnet_transport(transport_conv, transport_norm)
        self.assertTrue(result["all_passed"])
        self.assertEqual(len(result["fixtures"]), 3)
        for fixture in result["fixtures"]:
            self.assertEqual(fixture["map_sites"], 12)
            self.assertEqual(fixture["counter_differences"], [])
            self.assertLess(fixture["logits_max_error"], 3e-6)

    def test_output_matching_changes_only_stream_observations(self):
        loader = DataLoader(TensorDataset(self.images, torch.arange(8) % 5), batch_size=4)
        before = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64, "input")
        after = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64, "output")
        self.assertFalse(torch.equal(before[0]["product"], after[0]["product"]))
        self.assertEqual(before[1]["count"], after[1]["count"])
        for key in ("sum", "product"):
            torch.testing.assert_close(before[1][key], after[1][key], atol=0, rtol=0)
        # Check the output site against the real full model, not a substitute branch.
        observed = []
        handle = self.sources[0].blocks[1].relu1.register_forward_hook(
            lambda _m, _i, output: observed.append(output.detach().clone()))
        with torch.inference_mode():
            self.sources[0](self.images[:4])
            first = self.sources[0].blocks[0](self.sources[0].stem(self.images[:4] * self.sources[0].mask))
            expected = self.sources[0].blocks[1].relu1(self.sources[0].blocks[1].bn1(first))
            torch.testing.assert_close(observed[0], expected, atol=0, rtol=0)
        handle.remove()

    def test_regular_output_coordinates_are_canonical_not_just_isomorphic(self):
        mapping = control_maps(4)[0]
        shuffled = torch.tensor([2, 0, 3, 1])
        moved = ZipMap(mapping.merge[shuffled], mapping.unmerge[:, shuffled], {})
        canonical = canonical_regular_map(moved)
        torch.testing.assert_close(quotient_actions(canonical.unmerge, "C4"), regular_actions(4), atol=0, rtol=0)
        torch.testing.assert_close(canonical.unmerge @ canonical.merge,
                                   mapping.unmerge @ mapping.merge, atol=0, rtol=0)
        u = torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]]).repeat(2,1)
        with self.assertRaisesRegex(ValueError, "four-coordinate"):
            canonical_regular_map(ZipMap((u/u.sum(0)).T, u, {}))

    def test_regular_fits_keep_group_action_and_allow_multiple_phase_coefficients(self):
        torch.manual_seed(274)
        observations = torch.randn(200, 8, dtype=torch.float64)
        record = dict(sum=observations.sum(0), product=observations.T @ observations, count=200)
        variants, actions = make_maps([record, record], dict(alpha=.3, beta=1., relative_ridge=1e-4), regular_only=True)
        for action in actions:
            torch.testing.assert_close(action, regular_actions(4), atol=0, rtol=0)
        for method in ("equal_mean", "fit_half", "fit_full"):
            for mapping in variants[method]:
                audit = regular_map_audit(mapping)
                self.assertEqual(audit["output_orbit_sizes"], [4])
                self.assertLess(audit["merge_identity_row_max_error"], 2e-6)
                if method != "equal_mean":
                    self.assertGreater(audit["merge_multiphase_blocks"], 0)
            model = ResidualPrefixMerge(self.sources, variants[method], actions=actions,
                                        normalization_maps=variants["equal_mean"]).eval()
            self.assertEqual(model.block.bn1.banks['4'].num_features, 1)
            self.assertEqual(model.block.bn2.banks['4'].num_features, 1)
            with torch.inference_mode():
                self.assertLess(hidden_equivariance(model, self.images[:2])["relative_rms"], 2e-5)

    def test_flops_include_decoders_and_skip_but_remove_source_prefixes(self):
        maps = control_maps(4)
        actions = [quotient_actions(m.unmerge, "C4") for m in maps]
        shared = ResidualPrefixMerge(self.sources, maps, actions=actions).eval()
        pair = SourcePair(copy.deepcopy(self.sources)).eval()
        shared_flops = inference_flops(shared, self.images[:1])["total"]
        pair_flops = inference_flops(pair, self.images[:1])["total"]
        # Two source prefixes become one, plus three fixed 4x4 pointwise maps.
        source_prefix = (4 * 25 + 2 * 4 * 4 * 9) * 29 * 29 * 2
        maps_flops = 3 * 4 * 4 * 29 * 29 * 2
        self.assertEqual(pair_flops - shared_flops, source_prefix - maps_flops)
        stage_maps = control_maps(4, interfaces=3)
        stage_actions = [quotient_actions(m.unmerge, "C4") for m in stage_maps]
        stage = ResidualPrefixMerge(self.sources, stage_maps, 2, stage_actions).eval()
        stage_flops = inference_flops(stage, self.images[:1])["total"]
        source_prefix = (4 * 25 + 4 * 4 * 4 * 9) * 29 * 29 * 2
        maps_flops = 4 * 4 * 4 * 29 * 29 * 2
        self.assertEqual(pair_flops - stage_flops, source_prefix - maps_flops)

    def test_fitted_graph_equivariance_decoder_before_bn_and_persistent_reload(self):
        loader = DataLoader(TensorDataset(self.images, torch.arange(8) % 5), batch_size=4)
        statistics = collect_statistics(self.sources, loader, torch.device("cpu"), 8, 64)
        variants, actions = make_maps(statistics, dict(alpha=0.3, beta=1.0, relative_ridge=1e-4))
        for method in ("equal_mean", "fit_half", "fit_full"):
            model = ResidualPrefixMerge(
                self.sources,
                variants[method],
                actions=actions,
                normalization_maps=variants["equal_mean"],
            )
            # Source prefixes are physically absent; the five-block task tails remain.
            for tail in model.suffixes:
                self.assertFalse(hasattr(tail, "stem"))
                self.assertFalse(hasattr(tail, "mask"))
                self.assertEqual(len(tail.blocks), 5)
            recalibrate_batch_norm(model, loader, torch.device("cpu"), 8)
            model.eval()
            observed = []
            handle = (
                model.suffixes[0]
                .blocks[0]
                .bn1.register_forward_pre_hook(
                    lambda _module, args: observed.append(args[0].detach().clone())
                )
            )
            with torch.inference_mode():
                result = model(self.images[:2])
                expected_input = model.suffixes[0].decoder(model.shared_features(self.images[:2]))
                torch.testing.assert_close(observed[0], expected_input)
                self.assertLess(hidden_equivariance(model, self.images[:2])["relative_rms"], 2e-5)
                torch.testing.assert_close(
                    model(torch.rot90(self.images[:2], 1, (-2, -1))), result, atol=3e-5, rtol=3e-4
                )
            handle.remove()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "model.pt"
                save_checkpoint(path, model, {})
                restored = ResidualPrefixMerge(
                    self.sources,
                    variants[method],
                    actions=actions,
                    normalization_maps=variants["equal_mean"],
                )
                restored.load_state_dict(
                    torch.load(path, weights_only=True)["state_dict"], strict=True
                )
                restored.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(restored(self.images[:2]), result)


if __name__ == "__main__":
    unittest.main()
