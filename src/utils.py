"""Plotting and checkpoint utilities."""
import os
import json
import time
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def save_checkpoint(model, optimizer, epoch, loss, path: str):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)


def load_checkpoint(model, path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("loss", None)


def save_sample_grid(images: torch.Tensor, path: str, nrow: int = 8, title: str = ""):
    """images: (N, C, H, W) in [-1, 1]"""
    images = (images.clamp(-1, 1) + 1) / 2.0  # [0, 1]
    n = min(len(images), nrow * nrow)
    images = images[:n].cpu().numpy()

    fig, axes = plt.subplots(nrow, nrow, figsize=(nrow * 1.5, nrow * 1.5))
    if title:
        fig.suptitle(title, fontsize=12)
    for i, ax in enumerate(axes.flatten()):
        if i < n:
            img = images[i].transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
            if img.shape[2] == 1:
                ax.imshow(img[:, :, 0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(img.clip(0, 1))
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curve(losses: list, path: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(losses)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MSE Loss")
    ax.set_title("DDPM Training Loss")
    ax.set_yscale("log")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_fid_vs_nfe(results: list, path: str):
    """results: list of dicts with keys sampler, nfe, fid."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for sampler in ("DDPM", "DDIM"):
        pts = [(r["nfe"], r["fid"]) for r in results if r["sampler"] == sampler]
        if pts:
            pts.sort()
            nfes, fids = zip(*pts)
            ax.plot(nfes, fids, marker="o", label=sampler)
    ax.set_xlabel("Number of Function Evaluations (NFE)")
    ax.set_ylabel("FID Score (lower is better)")
    ax.set_title("FID vs. NFE: DDPM vs. DDIM")
    ax.legend()
    ax.set_xscale("log")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_time_vs_nfe(results: list, path: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    for sampler in ("DDPM", "DDIM"):
        pts = [(r["nfe"], r["wall_clock_s"]) for r in results if r["sampler"] == sampler]
        if pts:
            pts.sort()
            nfes, times = zip(*pts)
            ax.plot(nfes, times, marker="s", label=sampler)
    ax.set_xlabel("Number of Function Evaluations (NFE)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Sampling Time vs. NFE")
    ax.legend()
    ax.set_xscale("log")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_metrics_json(results: list, path: str):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def save_metrics_csv(results: list, path: str):
    if not results:
        return
    keys = list(results[0].keys())
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in results:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
