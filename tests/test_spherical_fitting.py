"""Run with the spherical environment; native kernels are optional elsewhere."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(importlib.util.find_spec("s2cnn"), "requires spherical-mnist-env")
class SphericalFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/spherical_mnist"))
        import zipit_protocol

        cls.protocol = zipit_protocol
        torch.set_num_threads(2)

    def test_dense_native_transport_and_general_so3_action(self):
        result = self.protocol.fitted_field_checks("cpu")
        self.assertTrue(result["passed"])
        self.assertLess(max(r["max_so3_commutator"] for r in result["checks"]), 1e-5)

    def test_task_fit_executes_all_candidates_saves_reload_and_reports(self):
        protocol = self.protocol
        torch.manual_seed(512)
        native = [protocol.build("s2cnn", 8, num_classes=5)[0].eval() for _ in range(2)]
        sources = [protocol.stack(m, "s2cnn", 8, fold_bn=False) for m in native]
        specs = [protocol.input_spec(protocol.weight(s.linear).shape[0]) for s in sources[0][:-1]]
        images = torch.randn(4, 1, 16, 16)
        indices = np.arange(4)
        val = np.arange(4, 10)
        classes = [list(range(5)), list(range(5, 10))]
        config = dict(batch_size=2, bandwidth=8)
        source_protocol = dict(source_sha256=["a", "b"], test_evaluated=False)
        metrics = dict(
            mean_task_accuracy=0.7,
            zipit_joint_rotated_accuracy=0.4,
            per_task=[dict(rotated_accuracy=0.7), dict(rotated_accuracy=0.7)],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = root / "original"
            reference = parent / "cross23"
            reference.mkdir(parents=True)

            def write(path, value):
                path.write_text(json.dumps(value))

            write(reference / "controls.json", dict(passed=True))
            write(reference / "matching.json", {"1.0": specs})
            write(
                reference / "summary.json",
                dict(
                    protocol=source_protocol,
                    variants={
                        key: dict(after=metrics)
                        for key in ("unmerged", "beta1__depth1", "beta1__depth2")
                    },
                ),
            )
            np.savez(
                reference / "indices.npz", calibration=indices, bn_training=indices, validation=val
            )
            output = root / "fitted/cross23"
            args = SimpleNamespace(
                pair="cross23", parent_run=parent, output_dir=output, device="cpu"
            )
            fixture = (
                native,
                sources,
                config,
                classes,
                images,
                None,
                indices,
                indices,
                val,
                source_protocol,
            )
            with (
                patch.object(protocol, "task_sources", return_value=fixture),
                patch.object(protocol, "training_views", side_effect=lambda *a: iter([images])),
                patch.object(
                    protocol,
                    "task_evaluate",
                    return_value=(metrics, np.zeros((6, 2, 10), np.float32), np.arange(6)),
                ),
            ):
                protocol.task_fit(args)
            self.assertEqual(json.loads((output / "complete.json").read_text())["variants"], 9)
            summary = json.loads((output / "summary.json").read_text())
            self.assertTrue(all(r["reload_passed"] for r in summary["variants"].values()))
            # A second fixture permits exercising the aggregation path too.
            import shutil

            shutil.copytree(output, output.parent / "cross32")
            protocol.task_fit_report(
                SimpleNamespace(parent_run=output.parent, output_dir=output.parent / "summary")
            )
            self.assertEqual(
                json.loads((output.parent / "summary/complete.json").read_text())["rows"], 18
            )


if __name__ == "__main__":
    unittest.main()
