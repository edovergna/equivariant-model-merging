"""Check quotient actions, nonlinear compatibility and mixed-orbit compression."""

import unittest
import io
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch import nn

from experiments.mnist.disjoint_tasks import build_task_model
from experiments.mnist.finite_group import planar_group, quotient_types, quotient_rank_reachable
from experiments.mnist.run import symmetry_actions
from experiments.mnist.orbit_merging import (
    OrbitBatchNorm,
    action_orbits,
    mixed_orbit_prefix,
    load_orbit_maps,
    orbit_ward,
    quotient_action,
    quotient_actions,
    reachable,
    scalar_ward,
    summarize_comparison,
    audit_partition_map,
)
from experiments.mnist.task_study import identity_maps
from experiments.mnist.zipit_eq import expand_equivariant_model


class OrbitMergingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_structural_audit_distinguishes_cosets_regular_and_invalid_partitions(self):
        # A C4 regular field quotiented by opposite orientations has two entries.
        u = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        result = audit_partition_map(u.T / 2, u, "C4")
        self.assertTrue(result["partition_closed"])
        self.assertTrue(result["group_law_exact"])
        self.assertEqual(result["fiber_action_kernel"], [0, 2])
        self.assertEqual(result["output_orbit_sizes"], [2])
        self.assertFalse(result["regular_weight_sharing"]["applicable"])
        self.assertEqual(result["merge_intertwiner_max_error"], 0.0)
        # A non-group-closed partition must fail even though M U = I exactly.
        bad = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        result = audit_partition_map((bad / bad.sum(0)).T, bad, "C4")
        self.assertFalse(result["partition_closed"])
        self.assertGreater(result["unmerge_intertwiner_max_error"], 0.0)
        self.assertEqual(result["merge_unmerge_identity_max_error"], 0.0)
        # Scrambled output order is legal and must be canonicalized first.
        group = planar_group("D4")
        u = torch.cat([torch.eye(8), group.right_regular_matrix(3)], 0)
        u = u[:, torch.tensor([3, 7, 1, 4, 6, 2, 0, 5])]
        result = audit_partition_map(u.T / 2, u, "D4")
        self.assertTrue(result["group_law_exact"])
        self.assertEqual(result["regular_weight_sharing"]["merge_max_error"], 0.0)
        self.assertEqual(result["fiber_action_kernel"], [0])
        # Epsilon scaling does not break symmetry but copying is no longer M^dagger.
        scaled = audit_partition_map(u.T / 2.00001, u, "D4")
        self.assertLess(scaled["merge_intertwiner_max_error"], 1e-12)
        self.assertGreater(scaled["copying_pseudoinverse_max_error"], 1e-6)

    def test_scalar_ward_greedily_minimizes_exact_standardized_reconstruction(self):
        torch.manual_seed(54)
        x = torch.randn(60, 8, dtype=torch.float64)
        z = (x - x.mean(0)) / x.std(0)
        mapping = scalar_ward(torch.corrcoef(x.T), 4)
        clusters = [[i] for i in range(8)]

        def error(partition):
            return sum(
                float((z[:, c] - z[:, c].mean(1, keepdim=True)).square().sum() / 59)
                for c in partition
            )

        for step in mapping.metadata["history"]:
            before = error(clusters)
            candidates = []
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    proposal = [c for k, c in enumerate(clusters) if k not in (i, j)]
                    proposal.append(clusters[i] + clusters[j])
                    candidates.append(error(proposal) - before)
            left, right = clusters.index(step["left"]), clusters.index(step["right"])
            clusters[left] += clusters[right]
            clusters.pop(right)
            delta = error(clusters) - before
            self.assertAlmostEqual(delta, min(candidates), places=10)
            self.assertAlmostEqual(delta, step["delta_standardized_sse"], places=10)
        torch.testing.assert_close(mapping.merge @ mapping.unmerge, torch.eye(4))
        self.assertAlmostEqual(
            error(clusters),
            sum(h["delta_standardized_sse"] for h in mapping.metadata["history"]),
            places=10,
        )

    def test_scalar_ward_duplicate_recovery_and_unconstrained_partition(self):
        torch.manual_seed(91)
        x = torch.randn(100, 8)
        duplicate = torch.cat([x, x], 1)
        mapping = scalar_ward(torch.corrcoef(duplicate.T), 8)
        torch.testing.assert_close(duplicate @ mapping.merge.T @ mapping.unmerge.T, duplicate)
        unstructured = scalar_ward(torch.corrcoef(x.T), 7)
        with self.assertRaisesRegex(ValueError, "no consistent"):
            quotient_actions(unstructured.unmerge, "D4")

    def test_d4_requires_reflection_closure_as_well_as_rotations(self):
        clusters = [[0, 2], [1, 3], [4], [5], [6], [7]]
        u = torch.zeros(8, 6)
        for k, members in enumerate(clusters):
            u[members, k] = 1
        quotient_action(u, 1, "D4")  # Rotation alone accepts the partition.
        with self.assertRaisesRegex(ValueError, "no consistent"):
            quotient_actions(u, "D4")

    def test_d4_matcher_and_quotient_obey_all_group_products(self):
        torch.manual_seed(98)
        correlation = torch.corrcoef(torch.randn(300, 32).T)
        group = planar_group("D4")
        for regular in (False, True):
            mapping = orbit_ward(correlation, 16, regular, "D4")
            actions = quotient_actions(mapping.unmerge, "D4")
            torch.testing.assert_close(mapping.merge @ mapping.unmerge, torch.eye(16))
            torch.testing.assert_close(
                torch.linalg.pinv(mapping.merge), mapping.unmerge, atol=1e-6, rtol=1e-6
            )
            if regular:
                self.assertTrue(all(size == 8 for size in mapping.metadata["orbit_sizes"]))
            for g in range(8):
                rho = torch.kron(torch.eye(4), group.left_regular_matrix(g))
                torch.testing.assert_close(mapping.merge @ rho, actions[g] @ mapping.merge)
                torch.testing.assert_close(rho @ mapping.unmerge, mapping.unmerge @ actions[g])
                for h in range(8):
                    torch.testing.assert_close(
                        actions[g] @ actions[h], actions[group.multiply(g, h)]
                    )

    def test_d4_rank_feasibility_tracks_actual_stabilizer_types(self):
        catalog = quotient_types("D4")
        self.assertEqual(sorted(catalog["sizes"]), [1, 2, 2, 2, 4, 4, 4, 8])
        for i, size in enumerate(catalog["sizes"]):
            counts = tuple(int(j == i) for j in range(len(catalog["sizes"])))
            for target in range(1, size + 1):
                possible = {catalog["sizes"][j] for j in catalog["images"][i]}
                self.assertEqual(quotient_rank_reachable(counts, target, "D4"), target in possible)
        counts = (2, 0, 0, 0, 0, 0, 0, 0)
        possible = {1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16}
        self.assertEqual(
            {n for n in range(1, 17) if quotient_rank_reachable(counts, n, "D4")}, possible
        )

    def test_d4_mixed_coset_prefix_and_full_backbone_are_equivariant(self):
        from experiments.mnist.zipit import ZipMap

        group = planar_group("D4")
        sources = [
            expand_equivariant_model(build_task_model("eq", 0.125, "D4")[0], False).eval()
            for _ in range(2)
        ]
        # Each regular field maps to G/{e,s}: four reflection cosets.
        cosets, remaining = [], set(range(8))
        while remaining:
            g = min(remaining)
            coset = sorted({g, group.multiply(g, 4)})
            cosets.append(coset)
            remaining.difference_update(coset)
        maps = []
        for fields in sources[0].fields:
            u = torch.zeros(16 * fields, 8 * fields)
            for field in range(2 * fields):
                for k, members in enumerate(cosets):
                    u[[8 * field + m for m in members], 4 * field + k] = 1
            maps.append(ZipMap((u / u.sum(0, keepdim=True)).T, u, {}))
        images = torch.randn(3, 1, 29, 29)
        for depth in (2, 4, 6):
            model = mixed_orbit_prefix(sources, maps, depth).eval()
            with torch.no_grad():
                expected = model(images)
                features = model.shared_features(images)
                for g, (_, transform) in enumerate(symmetry_actions("D4")):
                    torch.testing.assert_close(
                        model(transform(images)), expected, atol=3e-5, rtol=3e-4
                    )
                    transformed = torch.einsum(
                        "ij,bjhw->bihw", getattr(model, f"action_{depth-1}")[g], transform(features)
                    )
                    torch.testing.assert_close(
                        model.shared_features(transform(images)), transformed, atol=3e-5, rtol=3e-4
                    )
                    torch.testing.assert_close(
                        model(transform(images), task="b"), expected[:, 5:], atol=3e-5, rtol=3e-4
                    )

    def test_comparison_joins_exact_sources_and_rejects_wrong_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            baseline, orbit = Path(temporary) / "baseline", Path(temporary) / "orbit"
            baseline.mkdir()
            orbit.mkdir()
            sources = [{"sha256": "source-a"}, {"sha256": "source-b"}]
            recipe = dict(
                training={"dataset": "fashion_mnist"},
                merging={"prefix_depths": [2]},
                calibration_indices=[1, 2],
            )
            rows = [
                dict(
                    replicate=0,
                    method=method,
                    prefix_depth=2,
                    beta=1.0,
                    batch_norm_policy="training_reset",
                    source_records=sources,
                    task_a_accuracy=0.6,
                    task_b_accuracy=0.6,
                    mean_task_accuracy=0.6,
                    joint_accuracy=0.4,
                    mean_invariance_error=0.0,
                )
                for method in ("official_scalar", "phase_blind_fields", "group_aware")
            ]
            protocol = dict(
                config={k: recipe[k] for k in ("training", "merging")},
                sources=sources,
                calibration_indices=[1, 2],
                replicate=0,
                test_evaluated=False,
            )
            variants = [
                dict(
                    rows[0],
                    method=method,
                    kind="shared",
                    strict_reload_passed=True,
                    mean_task_accuracy=score,
                )
                for method, score in (("orbit_ward_regular", 0.65), ("orbit_ward_mixed", 0.62))
            ]
            for path, value in [
                (baseline / "summary_protocol.json", {"recipe": recipe}),
                (baseline / "results.json", rows),
                (orbit / "protocol.json", protocol),
                (orbit / "results.json", variants),
                (orbit / "complete.json", {"rows": 2, "test_evaluated": False}),
            ]:
                path.write_text(json.dumps(value))
            summarize_comparison(baseline, [orbit])
            result = json.loads((baseline / "comparison.json").read_text())
            self.assertAlmostEqual(result["paired_differences"][0]["task_mean_delta_pp"], 5.0)
            self.assertEqual(len(result["summary"]), 5)
            scalar = Path(temporary) / "scalar"
            scalar.mkdir()
            scalar_row = dict(variants[0], method="ward_scalar", mean_task_accuracy=0.61)
            for name, value in (
                ("protocol.json", protocol),
                ("results.json", [scalar_row]),
                ("complete.json", {"rows": 1, "test_evaluated": False}),
            ):
                (scalar / name).write_text(json.dumps(value))
            summarize_comparison(baseline, [orbit], [scalar], confirmatory_replicates=[0])
            result = json.loads((baseline / "comparison.json").read_text())
            control = next(
                r
                for r in result["paired_differences"]
                if r["method"] == "orbit_ward_regular" and r["baseline"] == "ward_scalar"
            )
            self.assertAlmostEqual(control["task_mean_delta_pp"], 4.0)
            self.assertAlmostEqual(control["confirmatory"]["task_mean_delta_pp"], 4.0)
            self.assertEqual(result["confirmatory_replicates"], [0])
            with self.assertRaisesRegex(ValueError, "Duplicate reconstruction"):
                summarize_comparison(baseline, [orbit], [scalar, scalar])
            protocol["sources"][0]["sha256"] = "wrong-source"
            (orbit / "protocol.json").write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, "sources or calibration"):
                summarize_comparison(baseline, [orbit])

    def test_old_numpy_metadata_loads_and_resaves_with_restricted_loader(self):
        original = {"merge": torch.eye(2), "metadata": {"history": [{"loss": np.float64(0.125)}]}}
        stream = io.BytesIO()
        torch.save(original, stream)
        stream.seek(0)
        restored = load_orbit_maps(stream)
        torch.testing.assert_close(restored["merge"], original["merge"])
        self.assertIs(type(restored["metadata"]["history"][0]["loss"]), float)
        portable = io.BytesIO()
        torch.save(restored, portable)
        portable.seek(0)
        torch.load(portable, weights_only=True)

    def test_mixed_quotients_preserve_fields_when_orientation_is_redundant(self):
        torch.manual_seed(61)
        base = torch.randn(500, 4, 1)
        observations = (base + 0.01 * torch.randn(500, 4, 4)).flatten(1)
        correlation = torch.corrcoef(observations.T)
        regular = orbit_ward(correlation, 8, regular_only=True)
        mixed = orbit_ward(correlation, 8)
        self.assertTrue(all(size == 4 for size in regular.metadata["orbit_sizes"]))
        self.assertTrue(any(size < 4 for size in mixed.metadata["orbit_sizes"]))
        losses = []
        for mapping in (regular, mixed):
            action = quotient_action(mapping.unmerge)
            torch.testing.assert_close(mapping.merge @ mapping.unmerge, torch.eye(8))
            torch.testing.assert_close(
                torch.linalg.pinv(mapping.merge), mapping.unmerge, atol=1e-6, rtol=1e-6
            )
            rho = torch.kron(torch.eye(4), planar_group("C4").left_regular_matrix(1))
            torch.testing.assert_close(mapping.merge @ rho, action @ mapping.merge)
            torch.testing.assert_close(rho @ mapping.unmerge, mapping.unmerge @ action)
            reconstructed = observations @ mapping.merge.T @ mapping.unmerge.T
            losses.append((reconstructed - observations).square().mean().sqrt().item())
        self.assertLess(losses[1], 0.03)
        self.assertGreater(losses[0], 0.4)

    def test_reachability_and_batchnorm_action(self):
        self.assertTrue(reachable(0, 0, 1, 1))
        self.assertTrue(reachable(0, 0, 1, 2))
        self.assertFalse(reachable(0, 0, 1, 3))
        self.assertTrue(reachable(0, 0, 2, 5))
        self.assertFalse(reachable(0, 0, 2, 7))
        orbits = [[0], [1, 2], [3, 4, 5, 6]]
        norm = OrbitBatchNorm(orbits, nn.BatchNorm2d(7))
        action = torch.eye(7)[:, [0, 2, 1, 6, 3, 4, 5]]
        self.assertEqual(sorted(map(len, action_orbits(action))), [1, 2, 4])
        images = torch.randn(8, 7, 9, 9)
        for training in (True, False):
            norm.train(training)
            transformed = torch.einsum("ij,bjhw->bihw", action, images.rot90(1, (-2, -1)))
            expected = torch.einsum("ij,bjhw->bihw", action, norm(images).rot90(1, (-2, -1)))
            torch.testing.assert_close(norm(transformed), expected, atol=2e-6, rtol=2e-5)

    def test_orbit_normalization_recovers_native_model_with_identity_maps(self):
        torch.manual_seed(3)
        native = build_task_model("eq", 0.125, "C4")[0].eval()
        expanded = expand_equivariant_model(native, False).eval()
        maps = identity_maps(expanded.fields)
        # Convert the regular identity maps to scalar-shaped maps, as in the
        # quotient model constructor; both descriptions have identical M/U.
        from experiments.mnist.task_study import channel_map

        maps = [channel_map(mapping) for mapping in maps]
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            expected = torch.cat((native(images), native(images)), 1)
            for depth in (2, 4, 6):
                model = mixed_orbit_prefix([expanded, expanded], maps, depth).eval()
                torch.testing.assert_close(model(images), expected, atol=3e-5, rtol=3e-4)
                for turn in range(4):
                    torch.testing.assert_close(
                        model(images.rot90(turn, (-2, -1))), expected, atol=3e-5, rtol=3e-4
                    )

    def test_full_depth_mixed_orbits_decode_before_group_pooling(self):
        from experiments.mnist.zipit import ZipMap

        torch.manual_seed(31)
        sources = [
            expand_equivariant_model(build_task_model("eq", 0.125, "C4")[0], False).eval()
            for _ in range(2)
        ]
        maps = []
        for fields in sources[0].fields:
            u = torch.zeros(8 * fields, 4 * fields)
            for field in range(2 * fields):
                for orientation in range(4):
                    u[4 * field + orientation, 2 * field + orientation % 2] = 1
            maps.append(ZipMap((u / u.sum(0, keepdim=True)).T, u, {}))
        model = mixed_orbit_prefix(sources, maps, 6).eval()
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            expected = model(images)
            for turn in range(4):
                torch.testing.assert_close(
                    model(images.rot90(turn, (-2, -1))), expected, atol=3e-5, rtol=3e-4
                )
        # Only the separate task readouts remain after the shared backbone;
        # the copy decoder is a stored index map preceding their group pool.
        self.assertTrue(
            all(isinstance(conv, nn.Identity) for suffix in model.suffixes for conv in suffix.convs)
        )
        self.assertTrue(all(hasattr(suffix, "boundary_indices") for suffix in model.suffixes))

    def test_actual_mixed_orbit_shared_prefix_remains_equivariant(self):
        torch.manual_seed(9)
        sources = [
            expand_equivariant_model(build_task_model("eq", 0.125, "C4")[0], False).eval()
            for _ in range(2)
        ]
        maps = []
        for fields in sources[0].fields[:2]:
            values = (
                torch.randn(300, 2 * fields, 1) + 0.03 * torch.randn(300, 2 * fields, 4)
            ).flatten(1)
            maps.append(orbit_ward(torch.corrcoef(values.T), 4 * fields))
        model = mixed_orbit_prefix(sources, maps, 2).eval()
        images = torch.randn(4, 1, 29, 29)
        with torch.no_grad():
            expected = model(images)
            features = model.shared_features(images)
            action = getattr(model, "action_1")
            for turn in range(4):
                torch.testing.assert_close(
                    model(images.rot90(turn, (-2, -1))), expected, atol=3e-5, rtol=3e-4
                )
                transformed = torch.einsum(
                    "ij,bjhw->bihw",
                    torch.linalg.matrix_power(action, turn),
                    features.rot90(turn, (-2, -1)),
                )
                torch.testing.assert_close(
                    model.shared_features(images.rot90(turn, (-2, -1))),
                    transformed,
                    atol=3e-5,
                    rtol=3e-4,
                )


if __name__ == "__main__":
    unittest.main()
