"""
src/inference/sampler.py
------------------------
Reverse-diffusion sampling of a batch (time steps or ensemble members) with temporal noise conditioning.

The UNet receives ``[x_t | x (AWI) | y_prev]``. How ``y_prev`` (the previous
hour, normalised) enters the model depends on ``temporal_mode``:

  ``"clean"``       — used as is (teacher forcing: the true ICON target or the previous
                      prediction without added noise)
  ``"pure_noise"``  — replaced by Gaussian noise (hard reset, no teacher forcing)
  ``"soft_reset"``  — forward-diffused to DDPM timestep ``soft_reset_step``
  ``"step"``        — forward-diffused to DDPM timestep ``noise_step`` (regular autoregressive step)
"""
from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def diffusion_sample(
    model: nn.Module,
    condition: torch.Tensor,
    scheduler,
    n_target_channels: int,
    num_inference_steps: int,
) -> torch.Tensor:
    """
    Reverse-diffusion sampling starting from Gaussian noise.

    condition : (B, C_cond, H, W) — ``[x | y_prev]`` in normalised space
    Returns   : (B, C_target, H, W) — denoised sample in normalised space
    """
    model.eval()
    device = condition.device
    B, _, H, W = condition.shape

    image = torch.randn(B, n_target_channels, H, W, device=device, dtype=condition.dtype)

    scheduler.set_timesteps(num_inference_steps)
    # Cosine schedule + Karras sigmas rounds the first timesteps to identical
    # integers; without an explicit begin index DPM-Solver would start at index 1
    # and run out of sigmas at the last step.
    if hasattr(scheduler, "set_begin_index"):
        scheduler.set_begin_index(0)

    for t in scheduler.timesteps:
        model_in = torch.cat([image, condition], dim=1)
        # Model output; its meaning (epsilon, sample or v) is set by ``diffusion.prediction_type``
        # and interpreted by the scheduler.
        model_out = model(model_in, timestep=t.expand(B).to(device)).sample
        image = scheduler.step(model_out, t, image).prev_sample

    return image


def _temporal_condition(
    y_prev: torch.Tensor,
    temporal_mode: str,
    tc_scheduler,
    noise_step: int,
    soft_reset_step: int | None,
) -> torch.Tensor:
    if temporal_mode == "clean":
        return y_prev
    if temporal_mode == "pure_noise":
        return torch.randn_like(y_prev)

    step = soft_reset_step if temporal_mode == "soft_reset" else noise_step
    t = torch.full((y_prev.shape[0],), step, device=y_prev.device, dtype=torch.long)
    return tc_scheduler.add_noise(y_prev, torch.randn_like(y_prev), t)


@torch.no_grad()
def sample_batch(
    model: nn.Module,
    x: torch.Tensor,
    y_prev: torch.Tensor,
    *,
    scheduler,
    tc_scheduler,
    num_inference_steps: int,
    n_target_vars: int,
    temporal_mode: str,
    noise_step: int,
    soft_reset_step: int | None,
    seed: int | None = None,
) -> torch.Tensor:
    """
    Sample a batch for the normalised input *x* ``(B, C_in, H, W)`` and previous
    prediction / target *y_prev* ``(B, C_target, H, W)``. The batch dimension may hold
    independent time steps or the members of an ensemble (all rows are sampled independently).

    When *seed* is given the temporal-condition noise and the reverse process are seeded with it
    and the global RNG state is restored afterwards. Returns ``(B, C_target, H, W)`` in
    normalised space.
    """
    device = x.device
    if seed is not None:
        rng_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)

    condition = torch.cat(
        [x, _temporal_condition(y_prev.to(device), temporal_mode, tc_scheduler, noise_step, soft_reset_step)],
        dim=1,
    )
    # bf16 autocast roughly halves the memory-bandwidth cost of the UNet; the result is cast back to fp32.
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = diffusion_sample(model, condition, scheduler, n_target_vars, num_inference_steps)

    if seed is not None:
        torch.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)

    return out.float()
