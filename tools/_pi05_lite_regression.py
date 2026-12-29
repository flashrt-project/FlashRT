"""Offline ridge regression and replay for the Pi0.5 Lite short paths."""

from __future__ import annotations

import numpy as np

PROMPT = "pick up the black bowl and place it on the plate"


def ridge(x, y):
    """Regularized least squares in standardized feature coordinates."""
    import torch

    if x.ndim != 2 or x.shape[1] != 1070 or len(x) < 2 or y.shape != (len(x), 6):
        raise ValueError("expected matching [N, 1070] and [N, 6] calibration matrices")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite regression inputs")
    a = torch.from_numpy(x).double().clone()
    z = torch.from_numpy(y).double()
    mean, scale = a.mean(0), a.std(0).clamp_min_(1.0e-4)
    a.sub_(mean).div_(scale)
    bias = z.mean(0)
    gram = a.T @ a
    gram.diagonal().add_(len(a))
    w = torch.linalg.solve(gram, a.T @ (z - bias)) / scale[:, None]
    packed = np.zeros((6, 1072), np.float32)
    packed[:, :1070] = w.T.float().numpy()
    packed[:, 1070] = (bias - mean @ w).float().numpy()
    if not np.isfinite(packed).all():
        raise ValueError("nonfinite fitted coefficients")
    return packed


def step_table(model):
    """Mutable step list of the offline model. The full grid is saved by the caller."""
    if isinstance(model._arguments, dict):
        return model._arguments["expert"]["steps"]
    return model._arguments.steps


def replay(model, z, code, indices, out, full):
    """Materialize raw coordinates and the final expert representation offline only."""
    import torch
    from pi05_lite_fit.data import check_stop

    from flash_rt.models.pi05.adaptive import _steps

    model._prompt_pipeline_cache.clear()
    step_table(model)[:] = _steps(full, code)["steps"]
    y = np.empty((len(indices), 10, 32), np.float32)
    h = np.empty((len(indices), 10, 1024), np.float32) if code != "0" else None
    previous = -1
    for i, j in enumerate(indices):
        frame, draw = divmod(int(j), 2)
        if frame != previous:
            check_stop(out)
            model._set_tokens(z["ids"][frame])
            previous = frame
        model.infer({"images": z["images"][frame]}, noise=z["noise"][frame, draw])
        # The synchronous frontend has completed. a_x is the normalized
        # Euler state, the first 10 expert residual rows are contiguous.
        y[i] = model._buffers["a_x"].view(torch.float32).view(10, 32).cpu().numpy()
        if h is not None:
            h[i] = model._buffers["a_residual"].view(torch.float32).view(-1, 1024)[:10].cpu().numpy()
    return y[:, :, :7].copy(), h
