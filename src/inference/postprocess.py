"""
src/inference/postprocess.py
----------------------------
Convert normalised model output into physical-space predictions.
"""
from __future__ import annotations

import pandas as pd
import torch

from src.utils.normalize import inv_normalize_tensor


def add_residual_back(
    pred_norm: torch.Tensor,
    x_norm: torch.Tensor,
    variables_target: list[str],
    variables_input: list[str],
    proc,
) -> torch.Tensor:
    """
    Add the normalised input back to the predicted normalised residuals.

    pred_norm : (B, C_target, H, W) — model output in normalised residual space
    x_norm    : (B, C_input,  H, W) — normalised input
    Returns the full normalised prediction (same shape as *pred_norm*).
    """
    precip_vars = set(proc.precip_vars)
    out = pred_norm.clone()
    for vi, var in enumerate(variables_target):
        residual = proc.residual_precipitation if var in precip_vars else proc.residual
        if residual:
            out[:, vi] += x_norm[:, variables_input.index(var)].to(out.device)
    return out


def to_physical(
    pred_norm: torch.Tensor,
    norm_stats_target: pd.DataFrame,
    variables_target: list[str],
    proc,
) -> torch.Tensor:
    """
    Inverse-normalise ``(B, C_target, H, W)`` predictions to physical units.
    Precipitation is clipped at 0 and values below 0.01 are set to 0.
    """
    out = inv_normalize_tensor(pred_norm, variables_target, norm_stats_target, proc)
    precip_vars = set(proc.precip_vars)
    for ci, var in enumerate(variables_target):
        if var in precip_vars:
            out[:, ci] = out[:, ci].clamp(min=0)
            out[:, ci][out[:, ci] < 0.01] = 0.0
    return out
