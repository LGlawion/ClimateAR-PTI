"""
src/model/trainer.py
--------------------
Conditional DDPM training with temporal noise conditioning.

For every mini-batch ``(x, y, y_prev)`` the UNet receives
``[noisy y_t | x (AWI) | y_prev]`` and predicts the diffusion target
(``diffusion.prediction_type``).

Temporal condition ``y_prev`` (target of the previous hour):
  * ``teacher_forcing: true``  — clean ``y_prev`` in training and validation
  * ``teacher_forcing: false`` — ``y_prev`` is noised with a random DDPM
    timestep during training and with timestep ``T - 2`` during validation
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.utils.plotting import plot_training_dashboard


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _reduce_mean(value: float, accelerator, device: torch.device) -> float:
    """Average a scalar across all DDP processes (no-op for a single process)."""
    if accelerator.num_processes <= 1:
        return value
    t = torch.tensor(value, device=device)
    return accelerator.reduce(t, reduction="mean").item()


class EarlyStopping:
    """Stop training when the monitored loss (lower is better) stagnates for *patience* epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.counter = 0

    def step(self, value: float) -> bool:
        """Register one observation; returns True when training should stop."""
        if self.best is None or value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class EMA:
    """
    Exponential moving average of the model parameters (shadow copy on the parameters' device).

    ``shadow ← decay · shadow + (1 − decay) · param`` after every optimiser step (fused
    ``torch._foreach_lerp_``, no host transfer); ``apply()`` temporarily swaps the live weights
    for the EMA weights. The shadow is moved to the CPU only when a checkpoint is written.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        unwrapped = model.module if hasattr(model, "module") else model
        self.shadow: dict[str, torch.Tensor] = {
            name: p.data.detach().clone()
            for name, p in unwrapped.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        unwrapped = model.module if hasattr(model, "module") else model
        names = [n for n, p in unwrapped.named_parameters() if p.requires_grad and n in self.shadow]
        params = dict(unwrapped.named_parameters())
        torch._foreach_lerp_(
            [self.shadow[n] for n in names], [params[n].data for n in names], 1.0 - self.decay
        )

    @contextlib.contextmanager
    def apply(self, model: nn.Module):
        unwrapped = model.module if hasattr(model, "module") else model
        backup: dict[str, torch.Tensor] = {}
        for name, p in unwrapped.named_parameters():
            if name in self.shadow:
                backup[name] = p.data.clone()
                p.data.copy_(self.shadow[name])
        try:
            yield
        finally:
            for name, p in unwrapped.named_parameters():
                if name in backup:
                    p.data.copy_(backup[name])

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    path: Path,
    ema: "EMA | None" = None,
) -> None:
    """Save model + optimizer (+ EMA) state; unwraps accelerate's DDP wrapper."""
    unwrapped = model.module if hasattr(model, "module") else model
    payload = {
        "epoch":                epoch,
        "val_loss":             val_loss,
        "model_state_dict":     unwrapped.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if ema is not None:
        payload["ema_state_dict"] = ema.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _bin_timestep_mse(
    ts_list: list[np.ndarray],
    mse_list: list[np.ndarray],
    epoch: int,
    split: str,
    T_max: int,
    n_bins: int,
    out_rows: list[dict],
) -> None:
    """Bin per-sample (timestep, MSE) pairs into n_bins buckets and append rows."""
    all_ts  = np.concatenate(ts_list)
    all_mse = np.concatenate(mse_list)
    bin_edges = np.linspace(0, T_max, n_bins + 1)
    for b in range(n_bins):
        mask = (all_ts >= bin_edges[b]) & (all_ts < bin_edges[b + 1])
        if mask.any():
            out_rows.append({
                "epoch":    epoch,
                "split":    split,
                "t_center": float(0.5 * (bin_edges[b] + bin_edges[b + 1])),
                "t_min":    float(bin_edges[b]),
                "t_max":    float(bin_edges[b + 1]),
                "mse_mean": float(all_mse[mask].mean()),
            })


def _diffusion_target(noise_scheduler, y: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    """Regression target of the model for the scheduler's ``prediction_type``."""
    pred_type = noise_scheduler.config.prediction_type
    if pred_type == "v_prediction":
        return noise_scheduler.get_velocity(y, noise, timesteps)
    if pred_type == "sample":
        return y
    return noise  # "epsilon"


def _noise_temporal_condition(y_prev: torch.Tensor, noise_scheduler, timesteps: torch.Tensor) -> torch.Tensor:
    """Forward-diffuse the temporal condition to the given DDPM timesteps."""
    return noise_scheduler.add_noise(y_prev, torch.randn_like(y_prev), timesteps)


def _write_metric_tables(
    metric_dir: Path,
    history_rows: list[dict],
    per_var_rows: list[dict],
    timestep_mse_rows: list[dict],
) -> None:
    pd.DataFrame(history_rows).to_csv(metric_dir / "training_history.csv", index=False)
    if per_var_rows:
        pd.DataFrame(per_var_rows).to_csv(metric_dir / "per_variable_losses.csv", index=False)
    if timestep_mse_rows:
        pd.DataFrame(timestep_mse_rows).to_csv(metric_dir / "timestep_mse.csv", index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Training step
# ─────────────────────────────────────────────────────────────────────────────

def _training_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    y_prev: torch.Tensor,
    noise_scheduler,
    optimizer: torch.optim.Optimizer,
    accelerator,
    max_grad_norm: float | None,
    teacher_forcing: bool,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Single DDPM training step.

    Returns
    -------
    loss, grad_norm, timesteps (B,), per-sample MSE (B,)
    """
    model.train()
    optimizer.zero_grad()

    B = y.shape[0]
    T = noise_scheduler.config.num_train_timesteps
    timesteps = torch.randint(0, T, (B,), device=y.device, dtype=torch.long)

    if not teacher_forcing:
        # Noise level of the temporal condition is sampled independently of the target timestep.
        timesteps_prev = torch.randint(0, T, (B,), device=y.device, dtype=torch.long)
        y_prev = _noise_temporal_condition(y_prev, noise_scheduler, timesteps_prev)

    condition = torch.cat([x, y_prev], dim=1)

    noise = torch.randn_like(y)
    noisy_y = noise_scheduler.add_noise(y, noise, timesteps)
    model_in = torch.cat([noisy_y, condition], dim=1)
    pred = model(model_in, timestep=timesteps).sample

    target = _diffusion_target(noise_scheduler, y, noise, timesteps)
    loss = F.mse_loss(pred, target)

    accelerator.backward(loss)
    clip = float("inf") if max_grad_norm is None else max_grad_norm
    grad_norm = float(accelerator.clip_grad_norm_(model.parameters(), clip))
    optimizer.step()

    with torch.no_grad():
        per_sample_mse = F.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))

    return (
        loss.item(),
        grad_norm,
        timesteps.detach().cpu().numpy(),
        per_sample_mse.detach().cpu().numpy(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_diffusion(
    config,
    model: nn.Module,
    accelerator,
    dataloader_train,
    dataloader_val,
    optimizer: torch.optim.Optimizer,
    noise_scheduler,
    run_dir: str | Path,
    ckpt_dir: str | Path,
    early_stopping: Optional[EarlyStopping] = None,
    lr_scheduler=None,
) -> nn.Module:
    """
    Conditional DDPM training loop with per-epoch validation.

    Validation computes the diffusion loss at random timesteps on the
    validation set (EMA weights when EMA is enabled). Best (lowest validation
    loss) and periodic checkpoints are written to *ckpt_dir*; training history,
    per-variable validation losses and per-timestep MSE are written to
    ``run_dir/metric_tables``.
    """
    run_dir    = Path(run_dir)
    ckpt_dir   = Path(ckpt_dir)
    metric_dir = run_dir / "metric_tables"
    metric_dir.mkdir(parents=True, exist_ok=True)

    device          = accelerator.device
    is_main         = accelerator.is_main_process
    params          = config.model.params
    n_epochs        = params.n_epochs
    eval_every      = params.eval_every
    max_grad_norm   = params.max_grad_norm
    teacher_forcing = bool(config.teacher_forcing)
    variables       = list(config.processing.target_variables)
    checkpoint_save = config.checkpoint_model
    T               = noise_scheduler.config.num_train_timesteps

    ema_decay = float(config.diffusion.ema_decay)
    ema = EMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    if is_main:
        print(f"  EMA          : {f'enabled (decay={ema_decay})' if ema else 'disabled'}")
        print(f"  Temporal cond: noise conditioning, teacher_forcing={teacher_forcing}")

    history_rows: list[dict] = []
    per_var_rows: list[dict] = []
    timestep_mse_rows: list[dict] = []
    best_val_loss = float("inf")

    if is_main:
        print(f"  {'Epoch':>5}  {'Train(loss)':>12}  {'Val(loss)':>10}  {'|g|':>7} {'LR':>9}")
        print(f"  {'─'*5}  {'─'*12}  {'─'*10}  {'─'*7} {'─'*9}")

    for epoch in range(1, n_epochs + 1):
        # ── Training ──────────────────────────────────────────────────────
        ep_loss, n_batches = 0.0, 0
        # Gradient norm statistics over finite steps only: with fp16 the loss scaler occasionally
        # overflows (norm = inf); the scaler skips these optimizer steps, so they are counted separately.
        gnorm_sum, n_finite, n_skipped = 0.0, 0, 0
        epoch_train_ts:  list[np.ndarray] = []
        epoch_train_mse: list[np.ndarray] = []

        for x, y, y_prev in tqdm(
            dataloader_train,
            desc=f"Epoch {epoch:>4}/{n_epochs}",
            leave=False,
            disable=not is_main,
            ncols=72,
        ):
            x, y, y_prev = x.to(device), y.to(device), y_prev.to(device)
            loss_val, gnorm, ts_np, ps_mse = _training_step(
                model, x, y, y_prev, noise_scheduler, optimizer, accelerator,
                max_grad_norm, teacher_forcing,
            )
            if ema is not None:
                ema.update(model)
            ep_loss += loss_val
            if np.isfinite(gnorm):
                gnorm_sum += gnorm
                n_finite += 1
            else:
                n_skipped += 1
            n_batches += 1
            epoch_train_ts.append(ts_np)
            epoch_train_mse.append(ps_mse)

        train_loss = _reduce_mean(ep_loss  / max(n_batches, 1), accelerator, device)
        gnorm_stats = accelerator.reduce(
            torch.tensor([gnorm_sum, n_finite, n_skipped], dtype=torch.float64, device=device), reduction="sum"
        ).tolist()
        mean_gnorm = gnorm_stats[0] / gnorm_stats[1] if gnorm_stats[1] > 0 else float("nan")
        skipped_steps = int(gnorm_stats[2])
        current_lr = optimizer.param_groups[0]["lr"]

        if lr_scheduler is not None:
            lr_scheduler.step()

        if is_main and epoch_train_ts:
            _bin_timestep_mse(epoch_train_ts, epoch_train_mse, epoch, "train", T, 20, timestep_mse_rows)

        # ── Validation (diffusion loss at random timesteps) ────────────────
        val_loss = float("nan")
        if epoch % eval_every == 0:
            model.eval()
            total_val_loss, n_val = 0.0, 0
            per_ch_val: np.ndarray | None = None
            epoch_val_ts:  list[np.ndarray] = []
            epoch_val_mse: list[np.ndarray] = []

            if is_main:
                print("  Validating ...", end="\r", flush=True)

            ema_ctx = ema.apply(model) if ema is not None else contextlib.nullcontext()
            with ema_ctx, torch.no_grad():
                for x_v, y_v, y_prev_v in dataloader_val:
                    x_v, y_v, y_prev_v = x_v.to(device), y_v.to(device), y_prev_v.to(device)
                    B = y_v.shape[0]

                    if not teacher_forcing:
                        # Validate against an (almost) fully noised temporal condition.
                        timesteps_prev = torch.full((B,), T - 2, device=device, dtype=torch.long)
                        y_prev_v = _noise_temporal_condition(y_prev_v, noise_scheduler, timesteps_prev)

                    timesteps_v = torch.randint(0, T, (B,), device=device, dtype=torch.long)
                    noise_v = torch.randn_like(y_v)
                    noisy_y_v = noise_scheduler.add_noise(y_v, noise_v, timesteps_v)
                    model_in_v = torch.cat([noisy_y_v, x_v, y_prev_v], dim=1)
                    pred_v = model(model_in_v, timestep=timesteps_v).sample
                    target_v = _diffusion_target(noise_scheduler, y_v, noise_v, timesteps_v)

                    total_val_loss += F.mse_loss(pred_v, target_v).item()
                    n_val += 1

                    pc = ((pred_v - target_v) ** 2).mean(dim=(0, 2, 3)).detach().cpu().numpy()
                    per_ch_val = pc if per_ch_val is None else per_ch_val + pc

                    ps_mse_v = F.mse_loss(pred_v, target_v, reduction="none").mean(dim=(1, 2, 3))
                    epoch_val_ts.append(timesteps_v.cpu().numpy())
                    epoch_val_mse.append(ps_mse_v.cpu().numpy())

            val_loss = _reduce_mean(total_val_loss / max(n_val, 1), accelerator, device)
            per_ch_val_mean = per_ch_val / max(n_val, 1) if per_ch_val is not None else np.zeros(len(variables))
            for vi, var in enumerate(variables):
                per_var_rows.append({"epoch": epoch, "split": "val", "var": var, "loss": float(per_ch_val_mean[vi])})

            if is_main and epoch_val_ts:
                _bin_timestep_mse(epoch_val_ts, epoch_val_mse, epoch, "val", T, 20, timestep_mse_rows)

        accelerator.wait_for_everyone()
        if is_main:
            val_str  = f"{val_loss:10.6f}" if not np.isnan(val_loss) else f"{'   ---':>10}"
            new_best = not np.isnan(val_loss) and val_loss < best_val_loss
            print(f"  {epoch:>5}  {train_loss:12.6f}  {val_str}  {mean_gnorm:7.4f}  {current_lr:9.2e}{' *' if new_best else ''}")

            history_rows.append({
                "epoch":      epoch,
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "grad_norm":  mean_gnorm,
                "lr":         current_lr,
            })
            _write_metric_tables(metric_dir, history_rows, per_var_rows, timestep_mse_rows)
            plot_training_dashboard(pd.DataFrame(history_rows), per_var_rows, timestep_mse_rows, variables, run_dir)

            if new_best:
                best_val_loss = val_loss
                _save_checkpoint(model, optimizer, epoch, val_loss, ckpt_dir / "best_model.pt", ema)
            if epoch % checkpoint_save == 0:
                _save_checkpoint(model, optimizer, epoch, val_loss, ckpt_dir / f"checkpoint_epoch{epoch:04d}.pt", ema)

        accelerator.wait_for_everyone()

        if early_stopping is not None and not np.isnan(val_loss):
            if early_stopping.step(val_loss):
                if is_main:
                    print(f"\n  Early stopping at epoch {epoch}.  Best val: {best_val_loss:.6f}\n")
                break

    if is_main:
        print(f"\n  Best val loss: {best_val_loss:.6f}  — done.\n")
    return model
