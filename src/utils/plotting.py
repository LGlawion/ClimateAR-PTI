"""
src/utils/plotting.py
---------------------
Training dashboard written to ``run_dir/plots/training_dashboard.png``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive; safe on HPC nodes
import matplotlib.pyplot as plt
import pandas as pd


def plot_training_dashboard(
    history: pd.DataFrame,
    per_var_rows: list[dict],
    timestep_mse_rows: list[dict],
    variables: list[str],
    run_dir: str | Path,
) -> None:
    """
    2 × 3 training-monitoring figure:
    train / val loss | per-variable val loss | MSE by diffusion timestep
    gradient norm    | learning rate          | (unused)
    """
    plots_dir = Path(run_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    ax_loss, ax_var, ax_ts, ax_grad, ax_lr, ax_off = axes.flatten()
    ax_off.axis("off")

    def style(ax, title, xlabel="Epoch", ylabel=None):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)
        ax.tick_params(axis="both", which="major", labelsize=8)
        ax.grid(True, alpha=0.25)

    # ── Train / val loss ─────────────────────────────────────────────────
    ax_loss.plot(history["epoch"], history["train_loss"], "o-", ms=3, color="tab:blue", label="Train")
    val_df = history.dropna(subset=["val_loss"])
    if not val_df.empty:
        ax_loss.plot(val_df["epoch"], val_df["val_loss"], "o-", ms=3, color="tab:orange", label="Val")
        best = val_df.loc[val_df["val_loss"].idxmin()]
        ax_loss.scatter([best["epoch"]], [best["val_loss"]], color="red", s=80, marker="*", zorder=5,
                        label=f"Best {best['val_loss']:.4g}")
        ax_loss.set_yscale("log")
    ax_loss.legend(fontsize=8)
    style(ax_loss, "Diffusion loss", ylabel="Loss")

    # ── Per-variable validation loss ─────────────────────────────────────
    df_pv = pd.DataFrame(per_var_rows)
    if not df_pv.empty:
        for var in variables:
            sub = df_pv[df_pv["var"] == var].sort_values("epoch")
            ax_var.plot(sub["epoch"], sub["loss"], "o--", ms=3, label=var)
        ax_var.set_yscale("log")
        ax_var.legend(fontsize=7)
    style(ax_var, "Per-variable val loss", ylabel="Loss")

    # ── MSE by diffusion timestep (most recent epoch) ────────────────────
    if timestep_mse_rows:
        df_ts = pd.DataFrame(timestep_mse_rows)
        for label, split, color in [("Train", "train", "tab:blue"), ("Val", "val", "tab:orange")]:
            df_s = df_ts[df_ts["split"] == split]
            if df_s.empty:
                continue
            last_ep = df_s["epoch"].max()
            df_last = df_s[df_s["epoch"] == last_ep].sort_values("t_center")
            ax_ts.plot(df_last["t_center"], df_last["mse_mean"], color=color, lw=1.5, label=f"{label} (ep {last_ep})")
            ax_ts.fill_between(df_last["t_center"], df_last["mse_mean"], alpha=0.15, color=color)
        ax_ts.legend(fontsize=8)
    style(ax_ts, "MSE by timestep (most recent epoch)", xlabel="Diffusion timestep t", ylabel="Mean MSE")

    # ── Gradient norm / learning rate ────────────────────────────────────
    ax_grad.plot(history["epoch"], history["grad_norm"], "o-", ms=3, color="tab:purple")
    style(ax_grad, "Gradient norm", ylabel="‖∇‖₂")
    ax_lr.plot(history["epoch"], history["lr"], "o-", ms=3, color="tab:green")
    style(ax_lr, "Learning rate", ylabel="LR")

    plt.suptitle(f"Training dashboard — {Path(run_dir).name}", fontsize=12)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(plots_dir / "training_dashboard.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
