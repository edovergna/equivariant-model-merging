"""Anchored linear reconstruction shared by finite-group and spherical mergers."""

import torch


def reconstruction_error(moment, merge, unmerge):
    residual = torch.eye(len(moment), dtype=moment.dtype) - unmerge @ merge
    return float(
        (residual @ moment @ residual.T).trace().clamp_min(0) / moment.trace().clamp_min(1e-30)
    )


def fit_decoder(moment, copying, strength=1.0, ridge=1e-4):
    """Fit residual decoding from frozen cluster means; return FP64 M=U^dagger.

    Callers enforce their group action on the supplied moments. Spherical
    whole-field maps act on channels and leave the orientation axis intact.
    """
    if not 0 <= strength <= 1 or ridge <= 0:
        raise ValueError("Require strength in [0,1] and positive relative ridge")
    q, u0 = moment.detach().double().cpu(), copying.detach().double().cpu()
    n, k = u0.shape
    if q.shape != (n, n) or not torch.isfinite(q).all():
        raise ValueError("Expected a finite second moment matching source width")
    if (
        not torch.all((u0 == 0) | (u0 == 1))
        or not torch.all(u0.sum(1) == 1)
        or not torch.all(u0.sum(0) > 0)
    ):
        raise ValueError("Reference decoder must copy a nonempty disjoint partition")
    m0 = (u0 / u0.sum(0)).T
    gram = m0 @ q @ m0.T
    penalty = max(ridge * float(gram.trace() / k), 1e-12)
    cross = (torch.eye(n) - u0 @ m0) @ q @ m0.T
    correction = torch.linalg.solve(gram + penalty * torch.eye(k), cross.T).T
    u = u0 + strength * correction
    m = torch.linalg.pinv(u, rtol=1e-12)
    torch.testing.assert_close(m0 @ u, torch.eye(k, dtype=torch.float64), atol=1e-8, rtol=1e-8)
    before, after = reconstruction_error(q, m0, u0), reconstruction_error(q, m, u)
    if after > before + 1e-8:
        raise AssertionError("Fitted subspace worsened reconstruction")
    return (
        m,
        u,
        dict(
            strength=strength,
            relative_ridge=ridge,
            absolute_ridge=penalty,
            baseline_reconstruction_mse_ratio=before,
            fitted_reconstruction_mse_ratio=after,
            anchored_decoder_mse_ratio=reconstruction_error(q, m0, u),
            decoder_condition_number=float(torch.linalg.cond(u)),
        ),
    )
