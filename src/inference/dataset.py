"""
src/inference/dataset.py
------------------------
InferenceDataset: AWI input + ICON target for an arbitrary hourly time range.

Exposes ``times``, ``rlat`` and ``rlon`` and the raw ICON target of the
previous hour (``get_prev_target``) used for teacher forcing.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from src.dataloader.dataloader import (
    NON_NEGATIVE_VARS,
    fill_nans_nearest,
    list_zarr_files,
    upsample_input,
)
from src.utils.normalize import normalize_variable_tensor


class InferenceDataset(Dataset):
    """
    Parameters
    ----------
    config : training config of the experiment (``.processing``)
    start, end : inclusive bounds as ISO-8601 strings with hour resolution, e.g. ``"2021-07-01 00:00"``
    norm_stats_input : training-period normalisation statistics of the input variables
    input_dir, target_dir : directories containing the AWI (input) / ICON (target) ``*.zarr`` stores

    ``__getitem__`` returns ``(x, y_icon, idx)`` with the normalised AWI input and the raw
    (physical-space) ICON target.
    """

    def __init__(
        self,
        config: object,
        start: str,
        end: str,
        norm_stats_input: pd.DataFrame,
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

        awi_files = list_zarr_files(input_dir)
        icon_files = list_zarr_files(target_dir)
        self.ds_cache_awi = {f: xr.open_zarr(f, chunks=None) for f in awi_files}
        self.ds_cache_icon = {f: xr.open_zarr(f, chunks=None) for f in icon_files}

        def _build_index(cache: dict) -> dict:
            idx: dict = {}
            for f, ds in cache.items():
                for i, t in enumerate(ds.time.values):
                    idx[np.datetime64(t, "ns")] = (f, i)
            return idx

        awi_idx = _build_index(self.ds_cache_awi)
        icon_idx = _build_index(self.ds_cache_icon)

        start_ns = np.datetime64(start.replace(" ", "T"), "ns")
        end_ns = np.datetime64(end.replace(" ", "T"), "ns")
        one_hour = np.timedelta64(1, "h")

        self.times: list = []
        self.samples: list = []       # (awi_file, awi_i, icon_file, icon_i)
        self.prev_samples: list = []  # (icon_file, icon_i) of t-1h, or None
        for t in sorted(set(awi_idx) & set(icon_idx)):
            if start_ns <= t <= end_ns:
                self.times.append(t)
                self.samples.append((*awi_idx[t], *icon_idx[t]))
                self.prev_samples.append(icon_idx.get(t - one_hour))

        ds_ref = self.ds_cache_icon[icon_files[0]]
        self.rlat = ds_ref.rlat.values[: self.lat_crop]
        self.rlon = ds_ref.rlon.values[: self.lon_crop]

    def __len__(self) -> int:
        return len(self.samples)

    def _load_icon(self, icon_f: str, icon_i: int) -> torch.Tensor:
        """Raw ICON target ``(C, H, W)``: non-negative variables clipped (values < 0.01 set to 0), NaNs filled."""
        ds = self.ds_cache_icon[icon_f].isel(time=icon_i)
        arr = np.stack([ds[v].values for v in self.target_variables], axis=0).astype(np.float32)
        for i, v in enumerate(self.target_variables):
            if v in NON_NEGATIVE_VARS:
                np.clip(arr[i], 0.0, None, out=arr[i])
                arr[i][arr[i] < 0.01] = 0.0
        return torch.from_numpy(fill_nans_nearest(arr))[:, : self.lat_crop, : self.lon_crop]

    def get_prev_target(self, idx: int) -> torch.Tensor | None:
        """Raw ICON target at t-1h of sample ``idx``; None if unavailable."""
        entry = self.prev_samples[idx]
        return None if entry is None else self._load_icon(*entry)

    def __getitem__(self, idx: int):
        awi_f, awi_i, icon_f, icon_i = self.samples[idx]

        x_ds = self.ds_cache_awi[awi_f].isel(time=awi_i)[self.input_variables]
        x = upsample_input(x_ds)[:, : self.lat_crop, : self.lon_crop]
        for i, v in enumerate(self.input_variables):
            x[i] = normalize_variable_tensor(x[i], v, self.norm_stats_input, self.proc)

        return x, self._load_icon(icon_f, icon_i), idx
