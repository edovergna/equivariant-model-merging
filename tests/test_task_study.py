"""Prefix transport and exact reference checks for the separate-task CNN study."""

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

from common.runtime import inference_flops, inference_latency, seed_everything
from common.zipit_reference import official
from experiments.mnist.disjoint_tasks import build_task_model
from experiments.mnist.data import test_data as heldout_data, training_data
from experiments.mnist.task_study import (
    PrefixTaskMerge,
    SourcePair,
    collect_statistics,
    identity_maps,
    load_config,
    map_checks,
    resources,
    same_training_recipe,
    selected_replicates,
    similarities,
    summarize,
)
from experiments.mnist.zipit import _merge_weight
from experiments.mnist.zipit_eq import expand_equivariant_model, match_regular_zipit
from experiments.mnist.finite_group import planar_group


class TaskStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_inference_flops_count_grouped_convolution_and_linear(self):
        model = nn.Sequential(
            nn.Conv2d(4, 6, 3, groups=2, bias=False), nn.Flatten(), nn.Linear(150, 5, bias=False)
        ).eval()
        images = torch.randn(2, 4, 7, 7)
        expected = 2 * 2 * 6 * 25 * 2 * 9 + 2 * 2 * 150 * 5
        self.assertEqual(inference_flops(model, images)["total"], expected)
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            inference_latency(model, images)

    def test_known_task_routing_matches_joint_heads(self):
        model = SourcePair([nn.Linear(4, 5), nn.Linear(4, 5)]).eval()
        images = torch.randn(3, 4)
        joint = model(images)
        torch.testing.assert_close(model(images, task="a"), joint[:, :5])
        torch.testing.assert_close(model(images, task="b"), joint[:, 5:])

    def test_dataset_dispatch_preserves_split_and_task_labels(self):
        dataset = TensorDataset(torch.zeros(200, 1, 29, 29), torch.arange(10).repeat(20))
        dataset.targets = dataset.tensors[1]
        config = dict(validation_size=20, split_seed=5, train_limit=None, validation_limit=None)
        from experiments.mnist.disjoint_tasks import RemappedTaskDataset

        for name, constructor in (("mnist", "MNIST"), ("fashion_mnist", "FashionMNIST")):
            other = "FashionMNIST" if constructor == "MNIST" else "MNIST"
            with patch(f"experiments.mnist.data.{constructor}", return_value=dataset) as source:
                with patch(f"experiments.mnist.data.{other}") as wrong:
                    training, validation, split = training_data(
                        "unused", dict(config, dataset=name)
                    )
                    heldout_data("unused", dataset=name)
                    wrong.assert_not_called()
            self.assertTrue(source.call_args_list[0].kwargs["train"])
            self.assertFalse(source.call_args_list[1].kwargs["train"])
            self.assertFalse(set(split["train"]) & set(split["validation"]))
            self.assertEqual(len(training) + len(validation), 200)
            for classes in ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9)):
                task = RemappedTaskDataset(training, classes)
                self.assertEqual({task[i][1] for i in range(len(task))}, set(range(5)))
                self.assertEqual(len(task), 90)
        with self.assertRaisesRegex(ValueError, "Unsupported dataset"):
            training_data("unused", dict(config, dataset="unknown"))

    def test_fashion_config_changes_only_dataset_and_rejects_mnist_recipe(self):
        root = Path(__file__).resolve().parents[1] / "configs/mnist"
        mnist = load_config(root / "stage1_disjoint_c4_5pairs.json")
        fashion = load_config(root / "stage1_fashion_c4_5pairs.json")
        self.assertEqual(fashion["training"]["dataset"], "fashion_mnist")
        self.assertFalse(same_training_recipe(mnist["training"], fashion["training"]))
        fashion["training"].pop("dataset")
        self.assertEqual(mnist, fashion)

    def test_fifteen_pair_recipe_preserves_all_hyperparameters(self):
        root = Path(__file__).resolve().parents[1] / "configs/mnist"
        previous = load_config(root / "stage1_fashion_d4_5pairs.json")
        expanded = load_config(root / "stage1_fashion_d4_15pairs.json")
        self.assertEqual(expanded["training"].pop("seeds"), list(range(15)))
        previous["training"].pop("seeds")
        self.assertEqual(previous, expanded)

    def test_duplicate_prefix_transport_and_parameter_removal(self):
        for tied in (True, False):
            seed_everything(4)
            source = build_task_model("eq", 0.125, "C4")[0]
            images = torch.randn(4, 1, 29, 29)
            source(images)
            source.eval()
            expanded = expand_equivariant_model(source, tied).eval()
            maps = identity_maps(expanded.fields)
            map_checks(maps, expanded.fields, True)
            for depth in (2, 4, 6):
                merged = PrefixTaskMerge([expanded, expanded], maps, depth).eval()
                with torch.no_grad():
                    for turn in range(4):
                        value = images.rot90(turn, (-2, -1))
                        expected = torch.cat([source(value)] * 2, 1)
                        torch.testing.assert_close(merged(value), expected, atol=3e-5, rtol=3e-4)
                        torch.testing.assert_close(
                            merged(value, task="a"), expected[:, :5], atol=3e-5, rtol=3e-4
                        )
                        torch.testing.assert_close(
                            merged(value, task="b"), expected[:, 5:], atol=3e-5, rtol=3e-4
                        )
                self.assertLess(
                    resources(merged)["parameters"], 2 * resources(expanded)["parameters"]
                )
                self.assertTrue(
                    all(isinstance(suffix.convs[0], nn.Identity) for suffix in merged.suffixes)
                )

    def test_scalar_and_field_statistics_share_exact_observations(self):
        generator = torch.Generator().manual_seed(9)
        x = torch.randn(35, 16, generator=generator, dtype=torch.float64)
        record = dict(sum=x.sum(0), product=x.T @ x, count=len(x))
        scalar, fields, _ = similarities(record)
        torch.testing.assert_close(scalar, torch.corrcoef(x.T).float(), atol=1e-6, rtol=1e-6)
        flattened = x.reshape(35, 4, 4).permute(0, 2, 1).reshape(-1, 4)
        torch.testing.assert_close(
            fields[0], torch.corrcoef(flattened.T).float(), atol=1e-6, rtol=1e-6
        )
        for phase in range(4):
            shifted = x.reshape(35, 4, 4).index_select(
                2, planar_group("C4").right_action_indices(phase)
            )
            shifted = shifted.permute(0, 2, 1).reshape(-1, 4)
            expected = torch.corrcoef(torch.cat((flattened, shifted), 1).T)[:4, 4:]
            torch.testing.assert_close(fields[phase], expected.float(), atol=1e-6, rtol=1e-6)
        sources = [
            expand_equivariant_model(build_task_model("eq", 0.125)[0], True).eval()
            for _ in range(2)
        ]
        loader = DataLoader(TensorDataset(torch.randn(4, 1, 29, 29), torch.arange(4)), batch_size=2)
        stats = collect_statistics(sources, loader, torch.device("cpu"), 4, 20)
        self.assertEqual(len(stats), 6)
        self.assertTrue(all(torch.isfinite(similarities(r)[0]).all() for r in stats))

    def test_d4_statistics_use_all_eight_coordinates_and_right_actions(self):
        torch.manual_seed(28)
        x = torch.randn(200, 32, dtype=torch.float64)
        scalar, fields, _ = similarities(dict(sum=x.sum(0), product=x.T @ x, count=len(x)), "D4")
        torch.testing.assert_close(scalar, torch.corrcoef(x.T).float(), atol=1e-6, rtol=1e-6)
        flattened = x.reshape(200, 4, 8).permute(0, 2, 1).reshape(-1, 4)
        for g in range(8):
            shifted = x.reshape(200, 4, 8).index_select(
                2, planar_group("D4").right_action_indices(g)
            )
            shifted = shifted.permute(0, 2, 1).reshape(-1, 4)
            expected = torch.corrcoef(torch.cat([flattened, shifted], 1).T)[:4, 4:]
            torch.testing.assert_close(fields[g], expected.float(), atol=1e-6, rtol=1e-6)

    def test_official_conv_and_bn_transport(self):
        functions, _ = official()
        x = torch.randn(64, 8)
        m, u = functions["match_tensors_zipit"](
            {"cossim": torch.corrcoef(x.T)}, r=0.5, a=0.3, b=1.0
        )
        layers = [nn.Conv2d(4, 4, 3, bias=False) for _ in range(2)]
        combined = _merge_weight(layers[0].weight, layers[1].weight, m, u, layers[0].weight.shape)
        reference = []
        graph = SimpleNamespace(succs=lambda _: [])
        for origin, layer in enumerate(layers):
            layer = copy.deepcopy(layer)
            context = SimpleNamespace(
                merge=2 * m[:, 4 * origin : 4 * (origin + 1)],
                unmerge=u[4 * origin : 4 * (origin + 1)],
                graph=graph,
            )
            functions["handle_conv2d"](context, True, 0, layer)
            functions["handle_conv2d"](context, False, 0, layer)
            reference.append(layer.weight)
        torch.testing.assert_close(combined, sum(reference) / 2, atol=1e-7, rtol=1e-6)
        normals = [nn.BatchNorm2d(4) for _ in range(2)]
        for norm in normals:
            with torch.no_grad():
                norm.weight.normal_()
                norm.bias.normal_()
        for name in ("weight", "bias", "running_mean", "running_var"):
            expected = m @ torch.cat([getattr(norm, name) for norm in normals])
            transformed = []
            for origin, norm in enumerate(normals):
                norm = copy.deepcopy(norm)
                context = SimpleNamespace(
                    merge=2 * m[:, 4 * origin : 4 * (origin + 1)], graph=graph
                )
                functions["handle_batchnorm2d"](context, True, 0, norm)
                transformed.append(getattr(norm, name))
            torch.testing.assert_close(expected, sum(transformed) / 2)

    def test_no_phase_control_uses_same_group_matcher(self):
        x = torch.randn(100, 32)
        record = dict(sum=x.double().sum(0), product=x.double().T @ x.double(), count=len(x))
        _, fields, _ = similarities(record)
        result = match_regular_zipit(fields, planar_group("C4"), beta=1, alignments=False)
        self.assertEqual(result.metadata["nonidentity_group_merges"], 0)
        map_checks([result], [4], True)

    def test_known_right_shift_recovery(self):
        torch.manual_seed(81)
        group = planar_group("C4")
        left = torch.randn(400, 4, 4, dtype=torch.float64)
        right = torch.stack(
            [
                left[:, field].index_select(1, group.right_action_indices(field))
                for field in range(4)
            ],
            1,
        )
        joint = torch.cat((left.flatten(1), right.flatten(1)), 1)
        record = dict(sum=joint.sum(0), product=joint.T @ joint, count=len(joint))
        _, correlations, _ = similarities(record)
        mapping = match_regular_zipit(correlations, group, beta=1)
        reconstructed = (
            joint @ mapping.channel_merge.double().T @ mapping.channel_unmerge.double().T
        )
        torch.testing.assert_close(reconstructed, joint, atol=1e-6, rtol=1e-6)
        self.assertGreater(mapping.metadata["nonidentity_group_merges"], 0)
        map_checks([mapping], [4], True)

    def test_replicate_selection_preserves_training_recipe(self):
        left = dict(seeds=[0], width_scale=0.25, epochs=31)
        right = dict(left, seeds=[0, 1, 2, 3, 4])
        self.assertTrue(same_training_recipe(left, right))
        self.assertFalse(same_training_recipe(left, dict(right, epochs=30)))
        self.assertEqual(selected_replicates(dict(training=right), [1, 4]), [1, 4])
        with self.assertRaises(ValueError):
            selected_replicates(dict(training=right), [5])
        with self.assertRaises(ValueError):
            selected_replicates(dict(training=right), [1, 1])

    def test_summary_uses_independent_pairs_and_paired_sample_sd(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = []
            for replicate in range(5):
                directory = root / f"pair_{replicate}"
                directory.mkdir()
                inputs.append(directory)
                sources = [
                    dict(
                        task=task,
                        model_seed=replicate + (10000 if task == "b" else 0),
                        sha256=f"{replicate}-{task}",
                    )
                    for task in ("a", "b")
                ]
                values = []
                for beta in (0.125, 1.0):
                    for depth in (2, 4, 6):
                        for method in ("official_scalar", "phase_blind_fields", "group_aware"):
                            accuracy = 0.6 + (
                                0.01 * (replicate + 1) if method == "group_aware" else 0
                            )
                            values.append(
                                dict(
                                    replicate=replicate,
                                    candidate=f"{method}_beta{beta}_depth{depth}",
                                    method=method,
                                    beta=beta,
                                    prefix_depth=depth,
                                    source_records=sources,
                                    batch_norm_policy="training_reset",
                                    task_a_accuracy=accuracy,
                                    task_b_accuracy=accuracy,
                                    mean_task_accuracy=accuracy,
                                    joint_accuracy=accuracy - 0.1,
                                    mean_invariance_error=0.0,
                                )
                            )
                protocol = dict(
                    config=dict(
                        training=dict(seeds=[replicate], epochs=31),
                        merging=dict(betas=[0.125, 1.0], prefix_depths=[2, 4, 6]),
                    ),
                    calibration_indices=[1, 2],
                    official={"revision": "test"},
                    implementation_sha256={"common/zipit_reference.py": "same"},
                    test_evaluated=False,
                )
                for name, value in (
                    ("protocol.json", protocol),
                    ("results.json", values),
                    ("complete.json", dict(rows=len(values), test_evaluated=False)),
                ):
                    (directory / name).write_text(json.dumps(value))
            output = root / "summary"
            summarize(inputs, output, list(range(5)))
            differences = json.loads((output / "paired_differences.json").read_text())
            self.assertAlmostEqual(differences[0]["task_mean_delta_pp"]["mean"], 3.0)
            self.assertAlmostEqual(differences[0]["task_mean_delta_pp"]["sd"], 2.5**0.5)
            self.assertAlmostEqual(differences[0]["new_pairs_task_mean_delta_pp"]["mean"], 3.5)
            self.assertEqual(differences[0]["wins"], 5)
            self.assertEqual(json.loads((output / "complete.json").read_text())["pairs"], 5)
            values = json.loads((inputs[1] / "results.json").read_text())
            for row in values:
                row["source_records"][0]["sha256"] = "0-a"
            (inputs[1] / "results.json").write_text(json.dumps(values))
            with self.assertRaisesRegex(ValueError, "reused"):
                summarize(inputs, root / "invalid_summary", list(range(5)))


if __name__ == "__main__":
    unittest.main()
