"""
src/dataloader/dataloader.py
----------------------------
PyTorch Dataset for AWI → ICON emulator downscaling.
"""
from __future__ import annotations

import glob
import os
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

from src.utils.normalize import normalize_variable_tensor

# AWI fields are stored on a coarse grid and are nearest-neighbour upsampled to ICON resolution.
INPUT_UPSAMPLE_SIZE = (183, 188)

NON_NEGATIVE_VARS = frozenset({"tp", "cp", "lsp", "q_850", "q_500", "q_250"})


def list_zarr_files(directory: str | os.PathLike) -> list[str]:
    """Sorted list of the ``*.zarr`` stores in *directory*; raises if there are none."""
    files = sorted(glob.glob(os.path.join(str(directory), "*.zarr")))
    if not files:
        raise FileNotFoundError(
            f"No *.zarr files found in '{directory}'. Check the 'paths' section of the config."
        )
    return files


def resolve_split_selector(split: str, data_config: object) -> Callable[[np.datetime64], bool]:
    """Return a callable deciding whether a timestamp belongs to the split ("train" | "val")."""
    if split == "train":
        train_years = getattr(data_config, "train_years", None)
        if train_years is not None:
            if len(train_years) == 0:
                raise ValueError("data.train_years is set but empty. Provide at least one year.")
            years = {int(y) for y in train_years}
            return lambda t: int(np.datetime_as_string(np.datetime64(t, "Y"), unit="Y")) in years

    period = getattr(data_config, f"{split}_period", None)
    if period is None:
        raise ValueError(f"Missing data.{split}_period in config.")
    if len(period) != 2:
        raise ValueError(f"data.{split}_period must be [start_date, end_date].")
    start = np.datetime64(period[0])
    end = np.datetime64(period[1])
    return lambda t: start <= t <= end


def fill_nans_nearest(arr: np.ndarray) -> np.ndarray:
    """Replace NaN values with the nearest valid value, per channel. Just in case, normally no NaNs are expected in ICON and AWI output.

    Uses ``scipy.ndimage.distance_transform_edt`` (exact Euclidean nearest
    neighbour). Channels that are entirely NaN are left unchanged.

    Parameters
    ----------
    arr : np.ndarray
        Shape ``(C, H, W)``, modified in place.
    """
    for c in range(arr.shape[0]):
        mask = np.isnan(arr[c])
        if mask.any() and not mask.all():
            idx: np.ndarray = distance_transform_edt(  # type: ignore[assignment]
                mask, return_distances=False, return_indices=True
            )
            arr[c] = arr[c][idx[0], idx[1]]
    return arr


def upsample_input(ds: xr.Dataset) -> torch.Tensor:
    """
    Stack the variables of a single-time-step *ds* into a ``(C, H, W)`` tensor
    from the coarse AWI grid to ``INPUT_UPSAMPLE_SIZE``. Non-negative variables are clamped at 0.
    """
    var_names = list(ds.data_vars)
    data = np.stack([ds[v].values for v in var_names], axis=0).astype(np.float32)
    data = fill_nans_nearest(data)

    fine = F.interpolate(
        torch.from_numpy(data).unsqueeze(0), size=INPUT_UPSAMPLE_SIZE, mode="nearest"
    ).squeeze(0)

    for i, var in enumerate(var_names):
        if var in NON_NEGATIVE_VARS:
            fine[i].clamp_(min=0.0)

    return fine


class ClimateDataset(Dataset):
    """
    Paired AWI (input) / ICON (target) dataset for one time split.

    ``__getitem__`` returns ``(x, y, y_prev)``:

    * ``x``      — upsampled, normalised AWI input
    * ``y``      — normalised ICON target (minus the normalised input for residual variables)
    * ``y_prev`` — plain normalised ICON target of the previous hour (temporal condition)


    Parameters
    ----------
    split : "train" | "val"
    config : full config (``.data`` and ``.processing``)
    norm_stats_input, norm_stats_target : normalisation statistics (variable-indexed DataFrames)
    input_dir, target_dir : directories containing the AWI (input) / ICON (target) ``*.zarr`` stores
    """

    def __init__(
        self,
        split: str,
        config: object,
        norm_stats_input: pd.DataFrame,
        norm_stats_target: pd.DataFrame,
        input_dir: str | os.PathLike,
        target_dir: str | os.PathLike,
    ) -> None:
        proc = config.processing
        self.proc = proc
        self.lat_crop = proc.lat_crop
        self.lon_crop = proc.lon_crop
        self.input_variables = list(proc.input_variables)
        self.target_variables = list(proc.target_variables)
        self.norm_stats_input = norm_stats_input
        self.norm_stats_target = norm_stats_target

        self.residual = proc.residual
        self.residual_precipitation = proc.residual_precipitation
        self.precip_vars = set(proc.precip_vars)
        missing = [v for v in self.target_variables if v not in self.input_variables]
        if missing and (self.residual or self.residual_precipitation):
            raise ValueError(
                f"Residual prediction requires every target variable in input_variables; missing: {missing}."
            )
        # Index of the matching input channel for every target variable.
        self.residual_input_indices = [self.input_variables.index(v) for v in self.target_variables]

        in_split = resolve_split_selector(split, config.data)

        self.ds_cache_x: dict = {}
        self.ds_cache_y: dict = {}
        x_index: dict = {}
        y_index: dict = {}
        # chunks=None: plain lazy zarr arrays; per-sample reads are ~10x faster than through dask.
        for f in list_zarr_files(input_dir):
            ds = xr.open_zarr(f, chunks=None)
            self.ds_cache_x[f] = ds
            for i, t in enumerate(ds.time.values):
                x_index[np.datetime64(t)] = (f, i)
        for f in list_zarr_files(target_dir):
            ds = xr.open_zarr(f, chunks=None)
            self.ds_cache_y[f] = ds
            for i, t in enumerate(ds.time.values):
                y_index[np.datetime64(t)] = (f, i)

        split_times = {t for t in set(x_index) & set(y_index) if in_split(t)}
        one_hour = np.timedelta64(1, "h")
        self.sample_times = sorted(t for t in split_times if t - one_hour in split_times)
        # (x_file, x_i, y_file, y_i, y_file_prev, y_i_prev)
        self.samples = [(*x_index[t], *y_index[t], *y_index[t - one_hour]) for t in self.sample_times]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_target(self, y_f: str, y_i: int) -> torch.Tensor:
        """Plain normalised target ``(C, H, W)`` of one time step (no residual)."""
        y_ds = self.ds_cache_y[y_f].isel(time=y_i)[self.target_variables]
        y_np = np.stack([y_ds[v].values for v in self.target_variables], axis=0).astype(np.float32)
        for i, v in enumerate(self.target_variables):
            if v in NON_NEGATIVE_VARS:
                np.clip(y_np[i], 0.0, None, out=y_np[i])
        y = torch.from_numpy(y_np)[:, :self.lat_crop, :self.lon_crop]
        for i, v in enumerate(self.target_variables):
            y[i] = normalize_variable_tensor(y[i], v, self.norm_stats_target, self.proc)
        return y

    def __getitem__(self, idx: int):
        x_f, x_i, y_f, y_i, y_f_prev, y_i_prev = self.samples[idx]

        x_ds = self.ds_cache_x[x_f].isel(time=x_i)[self.input_variables]
        y_time = self.ds_cache_y[y_f].isel(time=y_i).time.values
        assert np.array_equal(x_ds.time.values, y_time), "Time mismatch between input and target!"

        x = upsample_input(x_ds)[:, :self.lat_crop, :self.lon_crop]
        for i, v in enumerate(self.input_variables):
            x[i] = normalize_variable_tensor(x[i], v, self.norm_stats_input, self.proc)

        y = self._load_target(y_f, y_i)

        # Temporal condition: normalised target one hour earlier.
        y_prev = self._load_target(y_f_prev, y_i_prev)

        # Residual prediction in normalised space: y ← y − x[matching input channel].
        for vi, (var, xi) in enumerate(zip(self.target_variables, self.residual_input_indices)):
            if var in self.precip_vars:
                if self.residual_precipitation:
                    y[vi] = y[vi] - x[xi]
            elif self.residual:
                y[vi] = y[vi] - x[xi]

        return x, y, y_prev
