"""
main.py
-------
Training entry-point: AWI → ICON emulator downscaling with a conditional DDPM
and temporal noise conditioning.

Usage
-----
    uv run main                          # auto-detects GPUs; re-execs with torchrun if > 1
    uv run main --config path/to/config.yaml
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import yaml
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.optim as optim
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.data import DataLoader

from src.dataloader.dataloader import (
    ClimateDataset,
    list_zarr_files,
    resolve_split_selector,
)
from src.model.builder import build_ddpm_scheduler, build_unet
from src.model.trainer import EarlyStopping, train_diffusion
from src.utils.normalize import load_norm_stats, save_norm_stats
from src.utils.utils import create_run_dir, get_config_path, resolve_path


def _to_ns(d):
    """Recursively convert a dict to SimpleNamespace for attribute-style access."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
    return d


def load_config(path: str = "config.yaml"):
    with open(path) as f:
        return _to_ns(yaml.safe_load(f))


def _build_lr_scheduler(optimizer, sched_config):
    """Linear warmup (eta_min → lr) → constant plateau → cosine annealing (→ eta_min), stepped per epoch.

    Note: ``CosineAnnealingLR`` is periodic. If training continues beyond
    warmup + plateau + decay epochs, the learning rate rises again (period 2 · decay_epochs).
    """
    eta_min = float(sched_config.eta_min)
    warmup_epochs = int(sched_config.warmup_epochs)
    plateau_epochs = int(sched_config.plateau_epochs)
    decay_epochs = int(sched_config.decay_epochs)

    base_lr = optimizer.param_groups[0]["lr"]
    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=eta_min / base_lr if base_lr > 0 else 1e-8,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    plateau = optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=plateau_epochs)
    decay = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=decay_epochs, eta_min=eta_min)
    return optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, plateau, decay],
        milestones=[warmup_epochs, warmup_epochs + plateau_epochs],
    )


def _auto_launch_multi_gpu(n_gpus_requested: int | None) -> None:
    """
    Re-launch the current process under ``torchrun`` with the requested number
    of GPUs when not already inside a distributed context.

    ``None`` / ``0`` use all available GPUs, ``1`` stays single-process.
    """
    if "LOCAL_RANK" in os.environ or "RANK" in os.environ:
        return

    n_available = torch.cuda.device_count()
    if n_available <= 0:
        return

    if n_gpus_requested is None or n_gpus_requested == 0:
        n_target = n_available
    else:
        n_target = min(int(n_gpus_requested), n_available)

    if n_target <= 1:
        return

    print(
        f"[AutoLaunch] using {n_target}/{n_available} GPU(s) — "
        f"re-launching with torchrun --nproc_per_node={n_target} ...",
        flush=True,
    )
    torchrun = shutil.which("torchrun") or str(Path(sys.executable).parent / "torchrun")
    os.execvp(torchrun, [torchrun, f"--nproc_per_node={n_target}", "--standalone"] + sys.argv)


def main():
    parser = argparse.ArgumentParser(description="AWI → ICON diffusion downscaling training")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    _auto_launch_multi_gpu(config.n_gpus)

    # gradient_as_bucket_view=True avoids the "Grad strides do not match" DDP warning.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False, gradient_as_bucket_view=True)
    accelerator = Accelerator(mixed_precision="fp16", kwargs_handlers=[ddp_kwargs])
    is_main = accelerator.is_main_process
    device = accelerator.device
    proc = config.processing
    params = config.model.params

    # Data and results locations from config.paths (null = current working directory).
    input_dir = get_config_path(config, "input_dir")
    target_dir = get_config_path(config, "target_dir")
    results_dir = get_config_path(config, "results_dir")

    # ── Run directory & normalisation statistics (main process only) ──────
    # Statistics are computed from the training period only.
    run_dir: str | None = None
    if is_main:
        run_dir = create_run_dir(config, args.config, str(results_dir))
        stats_kwargs = dict(
            in_period=resolve_split_selector("train", config.data),
            precip_vars=proc.precip_vars,
            precip_log=proc.precip_log,
            epsilon=proc.epsilon,
        )
        save_norm_stats(list_zarr_files(input_dir), f"{run_dir}/norm_stats_input_AWI.csv", **stats_kwargs)
        save_norm_stats(list_zarr_files(target_dir), f"{run_dir}/norm_stats_target_ICON.csv", **stats_kwargs)

    # Broadcast run_dir to every process; all wait until the CSV files are written.
    bcast = [run_dir]
    if accelerator.num_processes > 1:
        dist.broadcast_object_list(bcast, src=0)
    run_dir = bcast[0]
    accelerator.wait_for_everyone()

    # If checkpoint_dir is set, checkpoints are stored there (in a folder named like the run).
    if getattr(config, "checkpoint_dir", None):
        ckpt_dir = resolve_path(config.checkpoint_dir) / Path(run_dir).name / "checkpoints"
    else:
        ckpt_dir = Path(run_dir) / "checkpoints"
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    norm_stats_input = load_norm_stats(f"{run_dir}/norm_stats_input_AWI.csv")
    norm_stats_target = load_norm_stats(f"{run_dir}/norm_stats_target_ICON.csv")

    # ── Datasets & DataLoaders ────────────────────────────────────────────
    dataset_train = ClimateDataset("train", config, norm_stats_input, norm_stats_target, input_dir, target_dir)
    dataset_val = ClimateDataset("val", config, norm_stats_input, norm_stats_target, input_dir, target_dir)

    loader_kwargs = dict(
        batch_size=params.batch_size, num_workers=32, pin_memory=True, persistent_workers=True,
    )
    loader_train = DataLoader(dataset_train, shuffle=True, **loader_kwargs)
    loader_val = DataLoader(dataset_val, shuffle=False, **loader_kwargs)

    # ── Model, optimiser, schedulers ──────────────────────────────────────
    noise_scheduler = build_ddpm_scheduler(config)
    model = build_unet(config).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=params.lr)
    lr_scheduler = _build_lr_scheduler(optimizer, config.lr_scheduler)

    model, optimizer, loader_train, loader_val = accelerator.prepare(
        model, optimizer, loader_train, loader_val
    )

    early_stopping = None
    if params.use_early_stopping:
        early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            min_delta=config.early_stopping_min_delta,
        )

    if is_main:
        width = 62
        print(f"\n{'='*width}")
        print("  AWI → ICON downscaling — DIFFUSION training")
        print(f"{'='*width}")
        print(f"  GPUs         : {accelerator.num_processes}x {device}")
        print(f"  Variables in : {list(proc.input_variables)}")
        print(f"  Variables out: {list(proc.target_variables)}")
        print(f"  Normalisation: {proc.normalize} (statistics from training period)")
        print(f"  Input dir    : {input_dir}")
        print(f"  Target dir   : {target_dir}")
        print(f"  Dataset      : {len(dataset_train)} train  |  {len(dataset_val)} val samples")
        print(f"  UNet (DDPM)  : {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
        print(f"  Timesteps    : {config.diffusion.num_train_timesteps}, beta schedule: {config.diffusion.beta_schedule}")
        print(f"  Results dir  : {run_dir}")
        print(f"  Checkpoint dir: {ckpt_dir}")
        print(f"{'='*width}\n")

    train_diffusion(
        config=config,
        model=model,
        accelerator=accelerator,
        dataloader_train=loader_train,
        dataloader_val=loader_val,
        optimizer=optimizer,
        noise_scheduler=noise_scheduler,
        run_dir=run_dir,
        ckpt_dir=ckpt_dir,
        early_stopping=early_stopping,
        lr_scheduler=lr_scheduler,
    )

    if is_main:
        print(f"\n  Training completed — results saved to: {run_dir}\n")


if __name__ == "__main__":
    main()
