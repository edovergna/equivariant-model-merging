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
