"""
src/model/builder.py
--------------------
Construction of the conditional UNet, the diffusion schedulers and checkpoint
loading — shared by training (``main.py``) and inference (``inference.py``).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from diffusers import (
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSDEScheduler,
    UNet2DModel,
)


def build_unet(config) -> UNet2DModel:
    """
    Conditional UNet with input channels ``[noisy target | AWI condition | y_{t-1}]``.
    The model predicts the diffusion target (``diffusion.prediction_type``) of the ICON fields.
    """
    n_in = len(config.processing.input_variables)
    n_out = len(config.processing.target_variables)
    params = config.model.params
    return UNet2DModel(
        sample_size=(config.processing.lat_crop, config.processing.lon_crop),
        in_channels=n_out + n_in + n_out,
        out_channels=n_out,
        layers_per_block=2,
        block_out_channels=tuple(params.block_out_channels),
        down_block_types=tuple(params.down_block_types),
        up_block_types=tuple(params.up_block_types),
    )


def _schedule_kwargs(config) -> dict:
    d = config.diffusion
    return dict(
        num_train_timesteps=int(d.num_train_timesteps),
        beta_schedule=str(d.beta_schedule),
        beta_start=float(d.beta_start),
        beta_end=float(d.beta_end),
        prediction_type=str(d.prediction_type),
    )


def _clip_kwargs(config) -> dict:
    d = config.diffusion
    return dict(clip_sample=bool(d.clip_sample), clip_sample_range=float(d.clip_sample_range))


def build_ddpm_scheduler(config) -> DDPMScheduler:
    """DDPM scheduler used for training and for the forward noising of the temporal condition."""
    return DDPMScheduler(**_schedule_kwargs(config), **_clip_kwargs(config))


def build_inference_scheduler(config, name: str):
    """Reverse-process scheduler for inference.

    ``ddpm`` (ancestral), ``ddim`` (deterministic), ``dpm`` (DPM-Solver++, 3rd order, Karras
    sigmas) or ``dpm_sde`` (DPM-Solver SDE).
    """
    name = str(name).lower()
    kwargs = _schedule_kwargs(config)
    if name == "ddim":
        return DDIMScheduler(**kwargs, **_clip_kwargs(config))
    if name == "ddpm":
        return DDPMScheduler(**kwargs, **_clip_kwargs(config))
    if name == "dpm":
        return DPMSolverMultistepScheduler(
            **kwargs,
            thresholding=False,
            algorithm_type="dpmsolver++",
            solver_order=3,
            use_karras_sigmas=True,
        )
    if name == "dpm_sde":
        return DPMSolverSDEScheduler(**kwargs)
    raise ValueError(f"Unknown noise scheduler '{name}'. Supported: ddim, ddpm, dpm, dpm_sde")


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    """
    Load weights from *checkpoint_path* into *model* in-place.
    EMA weights are preferred when present in the checkpoint.
    """
    # numpy scalars appear in checkpoints saved before PyTorch 2.6; allowlist them.
    safe_extras = [np.float32, np.float64, np.int32, np.int64]
    try:
        import numpy._core.multiarray as _npcm
        safe_extras.append(_npcm.scalar)
    except Exception:
        pass
    with torch.serialization.safe_globals(safe_extras):
        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        except Exception:
            # Older checkpoints may contain non-tensor objects.
            warnings.warn(
                f"Safe loading (weights_only=True) of {checkpoint_path} failed; falling back to "
                "full pickle deserialisation (weights_only=False), which can execute arbitrary "
                "code. Only load checkpoints from trusted sources.",
                stacklevel=2,
            )
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "ema_state_dict" in ckpt:
        state = {k: v.to(device) for k, v in ckpt["ema_state_dict"]["shadow"].items()}
    else:
        state = ckpt["model_state_dict"]

    model.load_state_dict(state)
    print(f"  Loaded weights from {checkpoint_path}")
    if "epoch" in ckpt:
        print(f"  Checkpoint epoch: {ckpt['epoch']}  val_loss: {ckpt.get('val_loss', '?'):.6g}")
