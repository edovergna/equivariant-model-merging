"""Numerical guards for the port, including GPU forward/backward parity."""

import copy
import json
import numpy as np
import torch
from models import build, reference
from data import project, rotations


def task_checks(device, config):
    """Guard disjoint digit tasks, five-class optimization and old checkpoints."""
    from run import TASKS, ROOT, loaders, task_selection, evaluate

    torch.set_num_threads(4)
    torch.manual_seed(71)
    labels = torch.arange(10)
    mask, mapped = task_selection(labels, TASKS["digits5_9"])
    assert torch.equal(mask, labels >= 5) and torch.equal(mapped, torch.arange(5))
    mask, mapped = task_selection(labels, TASKS["all"])
    assert mask.all() and torch.equal(mapped, labels)
    report = {"passed": False, "device": device, "tasks": {}, "models": {}}
    splits = {}
    for task in ("digits0_4", "digits5_9"):
        selected = {**config, "task": task, "class_ids": TASKS[task], "num_classes": 5}
        training, validation, train_ids, val_ids, cache = loaders(selected)
        assert torch.equal(training.tensors[1].unique(), torch.arange(5))
        assert torch.equal(validation.tensors[1].unique(), torch.arange(5))
        splits[task] = train_ids.copy(), np.asarray(val_ids).copy()
        report["tasks"][task] = {
            "class_ids": TASKS[task],
            "training_examples": len(training),
            "validation_examples": len(validation),
            "cache": str(cache),
        }
    a, b = splits.values()
    for index, expected in ((0, 55000), (1, 5000)):
        assert not np.intersect1d(a[index], b[index]).size
        assert len(np.union1d(a[index], b[index])) == expected
    assert not np.intersect1d(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])).size
    for family, bandwidth in (("s2cnn", 8), ("cnn", 30)):
        model, architecture = build(family, bandwidth, num_classes=5)
        model.to(device).train()
        x = torch.rand(4, 1, 2 * bandwidth, 2 * bandwidth, device=device)
        labels = torch.tensor([0, 1, 3, 4], device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        logits = model(x)
        assert logits.shape == (4, 5)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        model.eval()
        restored, _ = build(family, bandwidth, num_classes=5)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.to(device).eval()
        with torch.inference_mode():
            torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
        # Compare the evaluator's five-output/two-view handling to direct inference.
        views = torch.stack([x.detach().cpu(), x.detach().cpu()], 1).mul(255).round().byte()
        metrics = evaluate(restored, [(views, labels.cpu())], device)
        with torch.inference_mode():
            predictions = restored(views[:, 1].to(device).float() / 255).argmax(1)
        accuracy = float((predictions == labels).float().mean())
        assert metrics["rotated_accuracy"] == metrics["unrotated_accuracy"] == accuracy
        report["models"][family] = {**architecture, "five_class_loss": float(loss.detach())}
        old = ROOT / f"results/spherical_mnist/classification/{family}/seed_0/best.pt"
        original, _ = build(family, 30)
        original.load_state_dict(
            torch.load(old, map_location="cpu", weights_only=False)["state_dict"], strict=True
        )
    report["passed"] = True
    print(json.dumps(report, indent=2), flush=True)
    print(
        "PASS: disjoint task partitions, label mappings, five-class gradients/evaluation/reload, original checkpoint compatibility",
        flush=True,
    )
    return report


def run(device):
    from s2cnn import S2Convolution, SO3Convolution, s2_near_identity_grid, so3_near_identity_grid

    torch.set_num_threads(4)
    torch.manual_seed(71)
    result = {"device": device, "layers": {}}
    generator = torch.Generator().manual_seed(27)
    images = torch.randint(0, 256, (4, 28, 28), generator=generator, dtype=torch.uint8)
    upstream = reference("gendata")
    matrix = upstream.rand_rotation_matrix(randnums=np.array([0.23, 0.41, 0.67]))
    expected = upstream.project_2d_on_sphere(
        images.numpy(), upstream.rotate_grid(matrix, upstream.get_projection_grid(8))
    )
    actual = project(images, 8, np.repeat(matrix[None], len(images), 0), dtype=torch.float64)
    delta = np.abs(actual.numpy().astype(int) - expected.astype(int))
    assert delta.max() <= 1, delta.max()
    result["projection_max_uint8_difference"] = int(delta.max())
    samples = rotations(64, generator)
    np.testing.assert_allclose(
        samples.transpose(0, 2, 1) @ samples, np.broadcast_to(np.eye(3), samples.shape), atol=2e-6
    )
    np.testing.assert_allclose(np.linalg.det(samples), 1, atol=2e-6)
    cases = {
        "s2": (
            S2Convolution(2, 3, 4, 4, s2_near_identity_grid(n_alpha=4, n_beta=1)),
            torch.randn(2, 2, 8, 8),
        ),
        "so3": (
            SO3Convolution(2, 3, 3, 3, so3_near_identity_grid(n_alpha=4, n_beta=1, n_gamma=4)),
            torch.randn(2, 2, 6, 6, 6),
        ),
    }
    for name, (cpu, x) in cases.items():
        x = x.requires_grad_()
        output = cpu(x)
        output.square().mean().backward()
        if name == "s2":
            rotated = cpu(x.detach().roll(2, -1))
            torch.testing.assert_close(rotated, output.detach().roll(2, -2), atol=2e-4, rtol=2e-4)
            # A general 3D rotation in spectral coordinates, on a bandlimited input.
            from s2cnn.soft.s2_fft import S2_fft_real, S2_ifft_real
            from s2cnn.soft.so3_rotation import _setup_so3_rotation, so3_rotation
            from s2cnn.utils.complex import complex_mm

            with torch.no_grad():
                low = S2_fft_real.apply(x.detach(), 3)
                bandlimited = S2_ifft_real.apply(low, 4)
                matrices = _setup_so3_rotation(
                    3, 0.2, 0.4, 0.3, device_type="cpu", device_index=None
                )
                rotated_coefficients = []
                for degree in range(3):
                    size = 2 * degree + 1
                    section = low[degree**2 : (degree + 1) ** 2]
                    rotated_coefficients.append(
                        complex_mm(
                            matrices[degree], section.reshape(size, -1, 2), conj_x=True
                        ).reshape_as(section)
                    )
                rotated_input = S2_ifft_real.apply(torch.cat(rotated_coefficients), 4)
                actual_rotation = cpu(rotated_input)
                expected_rotation = so3_rotation(cpu(bandlimited), 0.2, 0.4, 0.3)
                torch.testing.assert_close(actual_rotation, expected_rotation, atol=3e-4, rtol=3e-3)
                result["general_so3_rotation_max_error"] = float(
                    (actual_rotation - expected_rotation).abs().max()
                )
        reference_gradient = x.grad.clone()
        assert torch.isfinite(reference_gradient).all()
        info = {"shape": list(output.shape), "cpu_gradient_norm": float(reference_gradient.norm())}
        if device == "cuda":
            gpu = copy.deepcopy(cpu).cuda()
            gx = x.detach().cuda().requires_grad_()
            go = gpu(gx)
            go.square().mean().backward()
            torch.cuda.synchronize()
            torch.testing.assert_close(go.cpu(), output.detach(), atol=1e-4, rtol=1e-3)
            torch.testing.assert_close(gx.grad.cpu(), reference_gradient, atol=1e-4, rtol=2e-3)
            for gp, cp in zip(gpu.parameters(), cpu.parameters()):
                torch.testing.assert_close(gp.grad.cpu(), cp.grad, atol=1e-4, rtol=2e-3)
            info["gpu_output_max_error"] = float((go.cpu() - output.detach()).abs().max())
            info["gpu_input_gradient_max_error"] = float(
                (gx.grad.cpu() - reference_gradient).abs().max()
            )
        result["layers"][name] = info
    for family, bandwidth in (("s2cnn", 8), ("cnn", 30)):
        model, metadata = build(family, bandwidth)
        model.to(device).train()
        x = torch.rand(2, 1, 2 * bandwidth, 2 * bandwidth, device=device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 1], device=device))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        model.eval()
        restored, _ = build(family, bandwidth)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.to(device).eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
        result[family] = {**metadata, "smoke_loss": float(loss.detach())}
    print(json.dumps(result, indent=2), flush=True)
    print(
        "PASS: upstream projection, Haar rotations, spectral SO(3) equivariance, optimizer steps and strict reloads"
        + ("; GPU forward/backward parity" if device == "cuda" else "; CPU backend"),
        flush=True,
    )
    return result
