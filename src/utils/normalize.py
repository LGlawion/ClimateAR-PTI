from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import xarray as xr


# ══════════════════════════════════════════════════════════════════════════
# Log transform primitives
# ══════════════════════════════════════════════════════════════════════════

def log_transform(x, epsilon: float):
    """log(x + ε) − log(ε)   →  zero-centered, non-negative output."""
    return np.log(x + epsilon) - np.log(epsilon)


def log_transform_torch(x: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Torch equivalent of :func:`log_transform`."""
    return torch.log(x + epsilon) - math.log(epsilon)


def inv_log_transform_torch(x: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Torch equivalent of :func:`inv_log_transform`."""
    return torch.exp(x + math.log(epsilon)) - epsilon


def _effective_norm_method(var: str, processing_config) -> str | None:
    """
    Return the normalization method to use for *var*.

    Precipitation variables (listed in ``processing_config.precip_vars``) use
    ``processing_config.normalize_precip`` when set; all other variables (and
    precip vars without a dedicated setting) fall back to
    ``processing_config.normalize``.
    """
    precip_vars = set(getattr(processing_config, "precip_vars", []))
    base_method = getattr(processing_config, "normalize", None)
    if var in precip_vars:
        return getattr(processing_config, "normalize_precip", base_method)
    return base_method


# ══════════════════════════════════════════════════════════════════════════
# Tensor-based normalization
# ══════════════════════════════════════════════════════════════════════════

def normalize_variable_tensor(
    x: torch.Tensor,
    var: str,
    stats_df: pd.DataFrame,
    processing_config,
) -> torch.Tensor:
    """
    Normalize a single-variable tensor using pre-computed statistics.

    If ``processing_config.precip_log`` is True and ``var`` is a precipitation
    variable, the log transform is applied first; the statistics in *stats_df*
    are already in log-space for these variables (see :func:`collect_file_stats`).
    """
    precip_vars = set(getattr(processing_config, "precip_vars", []))
    precip_log  = getattr(processing_config, "precip_log", False)
    epsilon     = getattr(processing_config, "epsilon", 0.001)
    method      = _effective_norm_method(var, processing_config)

    if precip_log and var in precip_vars:
        x = log_transform_torch(x, epsilon)

    if method is None:
        return x

    s = stats_df.loc[var].to_dict()

    if method == "minmax":
        return (x - s["min"]) / (s["max"] - s["min"] + 1e-8)
    elif method == "minmax_sym":
        return ((x - s["min"]) / (s["max"] - s["min"] + 1e-8)) * 2.0 - 1.0
    elif method == "zscore":
        return (x - s["mean"]) / (s["std"] + 1e-8)
    else:
        raise ValueError(
            f"Unknown normalize method '{method}' for variable '{var}'. "
            "Choose from: 'minmax', 'minmax_sym', 'zscore'."
        )


def inv_normalize_variable_tensor(
    x: torch.Tensor,
    var: str,
    stats_df: pd.DataFrame,
    processing_config,
) -> torch.Tensor:
    """Inverse of :func:`normalize_variable_tensor`."""
    precip_vars = set(getattr(processing_config, "precip_vars", []))
    precip_log  = getattr(processing_config, "precip_log", False)
    epsilon     = getattr(processing_config, "epsilon", 0.001)
    method      = _effective_norm_method(var, processing_config)

    if method is not None:
        s = stats_df.loc[var].to_dict()
        if method == "minmax":
            x = x * (s["max"] - s["min"]) + s["min"]
        elif method == "minmax_sym":
            x = ((x + 1.0) / 2.0) * (s["max"] - s["min"]) + s["min"]
        elif method == "zscore":
            x = x * s["std"] + s["mean"]
        else:
            raise ValueError(f"Unknown normalize method '{method}' for variable '{var}'.")

    if precip_log and var in precip_vars:
        x = inv_log_transform_torch(x, epsilon)

    return x


def inv_normalize_tensor(
    data: torch.Tensor,
    variables: list[str],
    stats_df: pd.DataFrame,
    processing_config,
) -> torch.Tensor:
    """Inverse-transform a tensor of shape ``(C,H,W)`` or ``(B,C,H,W)``."""
    out = data.clone()

    if out.ndim == 3:
        for i, var in enumerate(variables):
            if var in stats_df.index:
                out[i] = inv_normalize_variable_tensor(out[i], var, stats_df, processing_config)
    elif out.ndim == 4:
        for i, var in enumerate(variables):
            if var in stats_df.index:
                out[:, i] = inv_normalize_variable_tensor(out[:, i], var, stats_df, processing_config)
    else:
        raise ValueError("Expected tensor with shape (C,H,W) or (B,C,H,W).")

    return out


# ══════════════════════════════════════════════════════════════════════════
# Statistics computation & CSV I/O
# ══════════════════════════════════════════════════════════════════════════

def select_training_files(files: list, in_period: Callable[[np.datetime64], bool]) -> list:
    """
    Files that belong to the training period, decided by the first time step of each file
    (only the time index is read).
    """
    selected = []
    for f in files:
        ds = xr.open_zarr(f)
        first = np.datetime64(ds.time.values[0])
        ds.close()
        if in_period(first):
            selected.append(f)
    return selected


def collect_file_stats(
    files: list,
    precip_vars: list | None = None,
    precip_log: bool = False,
    epsilon: float = 0.001,
) -> pd.DataFrame:
    """
    Read the per-variable attributes (min, max, mean, std) of each zarr file; no data is loaded.
    Returns a long-format DataFrame with one row per (file, variable).

    For precipitation variables with ``precip_log=True``:

    * min / max → exact log transform (monotone)
    * mean / std → exact log-space attributes ``log_mean_eps{eps}`` / ``log_std_eps{eps}``
    """
    _precip_vars: set = set(precip_vars or [])
    eps_key = str(epsilon).replace(".", "p")   # e.g. 0.01 → "0p01"
    log_mean_key = f"log_mean_eps{eps_key}"
    log_std_key  = f"log_std_eps{eps_key}"

    records = []
    for f in files:
        ds = xr.open_zarr(f)
        fname = Path(f).name
        for var in ds.data_vars:
            attrs = ds[var].attrs
            vmin  = float(attrs.get("min",  float("nan")))
            vmax  = float(attrs.get("max",  float("nan")))
            vmean = float(attrs.get("mean", float("nan")))
            vstd  = float(attrs.get("std",  float("nan")))

            if precip_log and var in _precip_vars:
                if log_mean_key in attrs and log_std_key in attrs:
                    vmean = float(attrs[log_mean_key])
                    vstd  = float(attrs[log_std_key])
                else:
                    raw_mean = vmean
                    vmean = float(log_transform(vmean, epsilon))
                    vstd  = vstd / (raw_mean + epsilon)
                vmin = float(log_transform(vmin, epsilon))
                vmax = float(log_transform(vmax, epsilon))

            records.append({
                "file":     fname,
                "variable": var,
                "min":      vmin,
                "max":      vmax,
                "mean":     vmean,
                "std":      vstd,
            })
        ds.close()
    return pd.DataFrame(records)


def aggregate_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-file statistics into global normalization parameters.

    * min  → global minimum across all per-file mins
    * max  → global maximum across all per-file maxs
    * mean → mean of per-file means (assumes ~equal samples per file)
    * std  → combined std via law of total variance:
              ``sqrt( mean(std_i²) + var(mean_i) )``
    """
    rows = []
    for var, g in df.groupby("variable"):
        combined = float(np.sqrt((g["std"] ** 2).mean() + g["mean"].var(ddof=0)))
        rows.append({
            "variable": var,
            "min":  g["min"].min(),
            "max":  g["max"].max(),
            "mean": g["mean"].mean(),
            "std":  combined,
        })
    return pd.DataFrame(rows).set_index("variable")


def save_norm_stats(
    files: list,
    save_path,
    in_period: Callable[[np.datetime64], bool],
    precip_vars: list | None = None,
    precip_log: bool = False,
    epsilon: float = 0.001,
) -> pd.DataFrame:
    """
    Aggregate the zarr attribute statistics of the files belonging to the training period
    (selected via *in_period*, see :func:`select_training_files`), save them to *save_path* as CSV
    and return them.
    """
    train_files = select_training_files(files, in_period)
    if not train_files:
        raise ValueError("No zarr file belongs to the training period.")
    agg = aggregate_stats(
        collect_file_stats(train_files, precip_vars=precip_vars, precip_log=precip_log, epsilon=epsilon)
    )
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(save_path)
    return agg


def load_norm_stats(csv_path) -> pd.DataFrame:
    """Load normalization statistics from a CSV file (variable as index)."""
    return pd.read_csv(csv_path, index_col="variable")
