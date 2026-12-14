"""
inference.py
------------
Inference entry-point: AWI → ICON emulator downscaling with a conditional DDPM and
autoregressive temporal noise conditioning. The only output is a NetCDF file.

Usage
-----
    uv run inference                                  # experiment from paths.experiment
    uv run inference --experiment /path/to/202610311151_AWI_to_ICON_diffusion_t2m_tp_exp103

--experiment       experiment folder (overrides ``paths.experiment`` of the inference config);
                   must contain ``config.yaml`` and the normalisation statistics
--config-inference path to the inference config (default: ``config_inference.yaml`` next to this file)

Experiment, data and prediction locations are read from the ``paths`` section of the inference
config; ``null`` entries mean the current working directory, relative paths are taken relative
to the current working directory.
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import xarray as xr
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.inference.dataset import InferenceDataset
from src.inference.postprocess import add_residual_back, to_physical
from src.inference.sampler import sample_batch
from src.inference.temporal_reset import parse_reset_interval, should_reset_temporal
from src.model.builder import (
    build_ddpm_scheduler,
    build_inference_scheduler,
    build_unet,
    load_checkpoint,
)
from src.utils.normalize import inv_normalize_tensor, load_norm_stats, normalize_variable_tensor
from src.utils.utils import get_config_path, resolve_path

# TF32 matrix-multiply precision: Tensor Cores on Ampere/Hopper with negligible accuracy loss.
torch.set_float32_matmul_precision("high")


def _to_ns(d):
    """Recursively convert dicts to SimpleNamespace."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
    return d


def _load_yaml(path: Path) -> SimpleNamespace:
    with open(path) as f:
        return _to_ns(yaml.safe_load(f))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AWI → ICON downscaling — inference")
    p.add_argument(
        "--experiment", default=None,
        help="Experiment folder (default: paths.experiment of the inference config; "
             "null there = current working directory).",
    )
    p.add_argument(
        "--config-inference",
        default=str(Path(__file__).parent / "config_inference.yaml"),
        help="Path to config_inference.yaml.",
    )
    return p.parse_args()


def _fail(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)


def _build_xarray(
    preds: np.ndarray,    # (T, E, C_out, H, W) physical
    awi: np.ndarray,      # (T, C_in, H, W)     physical
    icon: np.ndarray,     # (T, C_out, H, W)    physical
    times: list,
    rlat: np.ndarray,
    rlon: np.ndarray,
    variables_target: list[str],
    variables_input: list[str],
) -> xr.Dataset:
    """Pack the results into an xarray Dataset with dims (time, rlat, rlon)."""
    dims = ["time", "rlat", "rlon"]
    data_vars: dict = {}

    for ci, var in enumerate(variables_input):
        data_vars[f"{var}_awi"] = (dims, awi[:, ci])

    for ci, var in enumerate(variables_target):
        data_vars[f"{var}_icon"] = (dims, icon[:, ci])

    n_members = preds.shape[1]
    for ci, var in enumerate(variables_target):
        for e in range(n_members):
            data_vars[f"{var}_pred_{e}"] = (dims, preds[:, e, ci])
        data_vars[f"{var}_pred_mean"] = (dims, preds[:, :, ci].mean(axis=1))

    return xr.Dataset(data_vars, coords={"time": times, "rlat": rlat, "rlon": rlon})


def _apply_slice(ds: xr.Dataset, coord: str, sl) -> xr.Dataset:
    """Crop *coord* by coordinate values [start, end]; falls back to index positions."""
    if sl is None:
        return ds
    try:
        return ds.sel({coord: slice(sl[0], sl[1])})
    except Exception:
        return ds.isel({coord: slice(int(sl[0]), int(sl[1]))})


def main() -> None:
    args = _parse_args()
    inference_config = _load_yaml(Path(args.config_inference))

    # Experiment / data / prediction locations (null = current working directory).
    # --experiment on the command line overrides paths.experiment of the inference config.
    exp_path = (
        resolve_path(args.experiment) if args.experiment
        else get_config_path(inference_config, "experiment")
    )
    input_dir = get_config_path(inference_config, "input_dir")
    target_dir = get_config_path(inference_config, "target_dir")
    predictions_dir = get_config_path(inference_config, "predictions_dir")

    # ── Experiment directory & configs ────────────────────────────────────
    if not exp_path.exists():
        _fail(f"Experiment directory not found: {exp_path}")
    if not (exp_path / "config.yaml").exists():
        _fail(f"No config.yaml found in {exp_path}")

    config = _load_yaml(exp_path / "config.yaml")
    proc = config.processing

    # Experiments trained before this option existed used the clean previous target.
    teacher_forcing = bool(getattr(config, "teacher_forcing", True))

    variables_input = list(proc.input_variables)
    variables_target = list(proc.target_variables)
    n_target_vars = len(variables_target)

    # ── Inference parameters ──────────────────────────────────────────────
    start_str = inference_config.time_period.start
    end_str = inference_config.time_period.end
    n_ensemble = int(inference_config.n_ensemble)
    num_inference_steps = int(inference_config.num_inference_steps)
    fixed_seed = None if inference_config.fixed_seed is None else int(inference_config.fixed_seed)
    noise_step = int(inference_config.temporal_condition_noise.step)

    num_train_timesteps = int(config.diffusion.num_train_timesteps)
    if not 0 <= noise_step < num_train_timesteps:
        _fail(
            "Invalid temporal_condition_noise.step in config_inference.yaml: "
            f"got {noise_step}, expected 0..{num_train_timesteps - 1}."
        )
    # At the maximum noise level y_{t-1} carries no information: every time step is independent
    # and the whole period is sampled in parallel batches instead of autoregressively.
    # Teacher-forcing experiments never add noise to y_{t-1}; the noise settings do not apply to them.
    parallel = noise_step == num_train_timesteps - 1 and not teacher_forcing
    batch_size = int(inference_config.batch_size) if parallel else 1
    # Mode of the regular autoregressive step: clean feedback (teacher forcing) or noised feedback.
    step_mode = "clean" if teacher_forcing else "step"

    reset_config = inference_config.temporal.reset
    reset_interval_h: float | None = None
    reset_anchor = "calendar"
    reset_soft_steps: int | None = None
    if reset_config.enabled and not parallel:
        reset_interval_h = parse_reset_interval(reset_config.interval)
        reset_anchor = str(reset_config.anchor).lower()
        reset_soft_steps = None if reset_config.soft_reset is None else int(reset_config.soft_reset)
        if teacher_forcing and reset_soft_steps is not None:
            print("  [Warning] temporal.reset.soft_reset is ignored for teacher-forcing experiments "
                  "(no noise is added to the previous state).", file=sys.stderr)
            reset_soft_steps = None

    device = torch.device(inference_config.gpu_name or "cuda") if torch.cuda.is_available() else torch.device("cpu")

    # ── Normalisation statistics (from the experiment directory) ──────────
    norm_in_path = exp_path / "norm_stats_input_AWI.csv"
    norm_tgt_path = exp_path / "norm_stats_target_ICON.csv"
    for p in (norm_in_path, norm_tgt_path):
        if not p.exists():
            _fail(f"Normalisation statistics not found: {p}")
    norm_stats_input = load_norm_stats(norm_in_path)
    norm_stats_target = load_norm_stats(norm_tgt_path)

    # ── Dataset & DataLoader ──────────────────────────────────────────────
    dataset = InferenceDataset(config, start_str, end_str, norm_stats_input, input_dir, target_dir)
    if len(dataset) == 0:
        _fail("No samples found for the requested time period.")
    for label, requested, available in (
        ("start", start_str, dataset.times[0]),
        ("end", end_str, dataset.times[-1]),
    ):
        if np.datetime64(requested.replace(" ", "T"), "ns") != available:
            print(f"  [Warning] requested {label} {requested} not available; using {available}", file=sys.stderr)

    # The autoregressive recurrence needs one chronological step at a time (batch size 1).
    n_workers = min(8, multiprocessing.cpu_count() // 2)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(n_workers > 0),
        prefetch_factor=2 if n_workers > 0 else None,
    )

    # ── Model, schedulers, checkpoint ─────────────────────────────────────
    model = build_unet(config).to(device)
    scheduler = build_inference_scheduler(config, inference_config.noise_scheduler)
    tc_scheduler = build_ddpm_scheduler(config)  # forward noising of the temporal condition

    # If checkpoint_dir was set during training, checkpoints live there (in a folder named like the run).
    checkpoint_dir = getattr(config, "checkpoint_dir", None)
    ckpt_dir = (
        resolve_path(checkpoint_dir) / exp_path.name / "checkpoints"
        if checkpoint_dir else exp_path / "checkpoints"
    )
    if inference_config.checkpoint:
        ckpt_path = ckpt_dir / inference_config.checkpoint
        if not ckpt_path.exists():
            _fail(f"Checkpoint not found: {ckpt_path}")
    else:
        ckpt_path = ckpt_dir / "best_model.pt"
        if not ckpt_path.exists():
            candidates = sorted(ckpt_dir.glob("*.pt"))
            if not candidates:
                _fail(f"No checkpoint found in {ckpt_dir}")
            ckpt_path = candidates[-1]

    print(f"\n  Experiment : {exp_path.name}")
    print(f"  Exp. path  : {exp_path}")
    print(f"  Input dir  : {input_dir}")
    print(f"  Target dir : {target_dir}")
    print(f"  Device     : {device}")
    print(f"  Period     : {start_str} → {end_str}  ({len(dataset)} samples)")
    print(f"  Ensemble   : {n_ensemble}")
    print(f"  Scheduler  : {type(scheduler).__name__}, {num_inference_steps} steps")
    if parallel:
        print(f"  Temporal condition: pure noise (step {noise_step}) — independent samples, batch size {batch_size}")
    else:
        if teacher_forcing:
            print("  Teacher forcing: previous prediction is fed back without noise "
                  "(temporal_condition_noise.step is not applied)")
        else:
            print(f"  Teacher forcing: False  |  temporal condition noise step: {noise_step}")
    if reset_interval_h is not None:
        print(f"  Temporal reset: {reset_anchor} anchor, interval={reset_interval_h}h, soft_reset={reset_soft_steps}")
    if fixed_seed is not None:
        print(f"  Fixed seed : {fixed_seed} (every time step is sampled with the same seed"
              f"{'' if parallel else '; ensemble members are drawn from that one seeded stream'})")
    load_checkpoint(model, ckpt_path, device)
    print(f"  Checkpoint : {ckpt_path.name}\n")
    model.eval()

    # ── Batched prediction ────────────────────────────────────────────────
    def predict(x_model: torch.Tensor, y_prev: torch.Tensor, temporal_mode: str, seed: int | None):
        """Returns (normalised, physical) predictions of shape (B, C_target, H, W)."""
        pred_norm = sample_batch(
            model, x_model, y_prev,
            scheduler=scheduler,
            tc_scheduler=tc_scheduler,
            num_inference_steps=num_inference_steps,
            n_target_vars=n_target_vars,
            temporal_mode=temporal_mode,
            noise_step=noise_step,
            soft_reset_step=reset_soft_steps,
            seed=seed,
        )
        pred_norm = add_residual_back(pred_norm, x_model, variables_target, variables_input, proc)
        pred_phys = to_physical(pred_norm, norm_stats_target, variables_target, proc)
        return pred_norm, pred_phys

    def target_to_prev_norm(target: torch.Tensor) -> torch.Tensor:
        """Normalise a physical ICON target (C_target, H, W) into a y_prev condition."""
        p = target.detach().clone().to(device)
        for ci, var in enumerate(variables_target):
            p[ci] = normalize_variable_tensor(p[ci], var, norm_stats_target, proc)
        return p

    preds_out: list[np.ndarray] = []
    awi_out: list[np.ndarray] = []
    icon_out: list[np.ndarray] = []

    def store(x_batch, icon_batch, pred_phys: torch.Tensor) -> None:
        """Append one batch: predictions (B, E, C, H, W), physical AWI input and ICON target."""
        preds_out.append(pred_phys.cpu().numpy())
        awi_out.append(inv_normalize_tensor(x_batch.clone(), variables_input, norm_stats_input, proc).numpy())
        icon_out.append(icon_batch.cpu().numpy())

    if parallel:
        # Independent samples: y_{t-1} is pure noise from the scheduler, no autoregression.
        print("  Running inference (independent samples) ...")
        for x_batch, icon_batch, _ in tqdm(loader, desc="  Batches", unit="batch"):
            x_model = x_batch.to(device)
            y_prev = torch.zeros(
                x_model.shape[0], n_target_vars, *x_model.shape[-2:], dtype=x_model.dtype, device=device
            )
            # The batch dimension already holds time steps; members are looped to bound memory.
            members = [
                predict(x_model, y_prev, "step", None if fixed_seed is None else fixed_seed + e)[1]
                for e in range(n_ensemble)
            ]
            store(x_batch, icon_batch, torch.stack(members, dim=1))
    else:
        # Strict autoregression: prediction(t, e) uses prediction(t-1, e). The ensemble members
        # are independent and sampled together along the batch dimension. At the first sample,
        # after a time gap and at scheduled resets the temporal condition is re-initialised
        # (clean ICON target t-1 when teacher forcing, pure noise otherwise; soft reset: noised
        # previous prediction).
        prev_state: torch.Tensor | None = None   # (E, C_target, H, W), normalised
        prev_idx: int | None = None
        prev_ts = None
        first_ts = None

        print("  Running inference (strict temporal autoregression) ...")
        for x_batch, icon_batch, idx_batch in tqdm(loader, desc="  Timesteps", unit="step"):
            x_model = x_batch.to(device)
            g_idx = int(idx_batch[0].item())
            current_ts = dataset.times[g_idx]

            gap = prev_state is None or prev_idx is None or g_idx != prev_idx + 1
            do_reset = should_reset_temporal(
                current_ts=current_ts,
                prev_ts=None if gap else prev_ts,
                interval_hours=reset_interval_h,
                anchor=reset_anchor,
                first_ts=first_ts,
            )

            temporal_mode = step_mode
            if do_reset:
                soft = reset_soft_steps is not None and prev_state is not None
                temporal_mode = "soft_reset" if soft else "pure_noise"
                if not soft:
                    tf_prev = None
                    if teacher_forcing:
                        raw_prev = dataset.get_prev_target(g_idx)
                        if raw_prev is None:
                            print(f"\n  [Warning] teacher_forcing: no t-1 target for {current_ts}; using pure noise.", flush=True)
                        else:
                            tf_prev = target_to_prev_norm(raw_prev)
                            temporal_mode = "clean"
                            print(f"\n  [TeacherForcing] clean ICON target (t-1h) used as y_prev for {current_ts}", flush=True)
                    if tf_prev is None:
                        # Shape placeholder only; the sampler replaces it by pure noise.
                        tf_prev = torch.zeros(n_target_vars, *x_model.shape[-2:], dtype=x_model.dtype, device=device)
                    prev_state = tf_prev.unsqueeze(0).repeat(n_ensemble, 1, 1, 1)
                if reset_interval_h is not None and not gap:
                    print(f"\r  [TemporalReset] {'soft' if soft else 'hard'} reset at {current_ts}", flush=True)

            assert prev_state is not None
            pred_norm, pred_phys = predict(
                x_model.expand(n_ensemble, -1, -1, -1), prev_state, temporal_mode, fixed_seed
            )
            prev_state = pred_norm.detach().clone()
            store(x_batch, icon_batch, pred_phys.unsqueeze(0))

            prev_idx = g_idx
            if first_ts is None:
                first_ts = current_ts
            prev_ts = current_ts

    print(f"  Done. {sum(len(p) for p in preds_out)} samples processed.\n")

    # ── Assemble xarray ───────────────────────────────────────────────────
    ds = _build_xarray(
        preds=np.concatenate(preds_out, axis=0),
        awi=np.concatenate(awi_out, axis=0),
        icon=np.concatenate(icon_out, axis=0),
        times=list(dataset.times),
        rlat=np.asarray(dataset.rlat),
        rlon=np.asarray(dataset.rlon),
        variables_target=variables_target,
        variables_input=variables_input,
    )

    t2m_keys = [k for k in ds.data_vars if k.startswith("t2m_")]
    if t2m_keys:
        ds = ds.assign({k: ds[k] - 273.15 for k in t2m_keys})
        print(f"  Converted {len(t2m_keys)} t2m variable(s) K→°C")

    ds = _apply_slice(ds, "rlat", inference_config.domain.rlat_slice)
    ds = _apply_slice(ds, "rlon", inference_config.domain.rlon_slice)

    # ── Save NetCDF ───────────────────────────────────────────────────────
    nc_base = predictions_dir
    nc_base.mkdir(parents=True, exist_ok=True)
    nc_name = inference_config.netcdf_name
    if nc_name:
        nc_filename = nc_name if nc_name.endswith(".nc") else f"{nc_name}.nc"
    else:
        nc_filename = f"{exp_path.name}.nc"
    nc_path = nc_base / nc_filename

    print(f"  Saving NetCDF → {nc_path} ...")
    if inference_config.save_only_predictions:
        ds = ds[[v for v in ds.data_vars if "pred" in v]]
    ds.to_netcdf(nc_path)
    print("  NetCDF saved.\n")


if __name__ == "__main__":
    main()
