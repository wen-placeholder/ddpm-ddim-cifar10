"""
Evaluate DDPM vs. DDIM across step-count sweep.
Measures FID, wall-clock time, and NFE for each configuration.
"""
import os
import argparse
import time
import torch
import numpy as np
from tqdm import tqdm

from src.model import UNet
from src.ddpm import DDPM
from src.ddim import DDIM
from src.data import get_cifar10_loaders
from src.fid import compute_fid_from_tensors
from src.utils import (
    load_checkpoint, save_sample_grid, save_metrics_json, save_metrics_csv,
    plot_fid_vs_nfe, plot_time_vs_nfe
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/ddpm_latest.pt")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--n_samples", type=int, default=2000,
                   help="Number of samples to generate for FID (>=2000 recommended)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps", type=int, nargs="+", default=[10, 20, 50, 100, 1000],
                   help="Step counts for DDIM sweep; 1000 also runs DDPM")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def collect_real_images(loader, n: int, device: str) -> torch.Tensor:
    """Collect n real images from loader."""
    images = []
    for x, _ in loader:
        images.append(x)
        if sum(b.shape[0] for b in images) >= n:
            break
    return torch.cat(images, dim=0)[:n].to(device)


def run_sampling(sampler_name: str, model, ddpm, ddim, shape, steps: int, batch_size: int):
    """Sample images and return (images, wall_clock_s, nfe)."""
    n = shape[0]
    all_images = []
    t_start = time.time()

    for i in range(0, n, batch_size):
        bs = min(batch_size, n - i)
        bshape = (bs, *shape[1:])
        if sampler_name == "DDPM":
            imgs = ddpm.sample(model, bshape, show_progress=(i == 0))
        else:
            imgs = ddim.sample(model, bshape, num_steps=steps, show_progress=(i == 0))
        all_images.append(imgs.cpu())

    wall_clock = time.time() - t_start
    nfe = steps * n
    return torch.cat(all_images, dim=0), wall_clock, nfe


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Evaluating on {device}")

    # Load model
    model = UNet(in_channels=3).to(device)
    epoch, _ = load_checkpoint(model, args.checkpoint, device)
    model.eval()
    print(f"Loaded checkpoint (epoch {epoch}): {args.checkpoint}")

    ddpm = DDPM(T=args.T, device=device)
    ddim = DDIM(ddpm, eta=0.0)

    # Collect real images
    print(f"Collecting {args.n_samples} real images...")
    _, test_loader = get_cifar10_loaders(args.data_dir, batch_size=args.batch_size,
                                         num_workers=args.num_workers)
    real_images = collect_real_images(test_loader, args.n_samples, device="cpu")
    print(f"Real images: {real_images.shape}")

    shape = (args.n_samples, 3, 32, 32)
    results = []

    for steps in args.steps:
        # --- DDIM ---
        print(f"\n[DDIM steps={steps}] Generating {args.n_samples} samples...")
        ddim_imgs, ddim_time, ddim_nfe = run_sampling(
            "DDIM", model, ddpm, ddim, shape, steps, args.batch_size
        )
        print(f"  Generated in {ddim_time:.1f}s, NFE={ddim_nfe}")
        print(f"  Computing FID...")
        ddim_fid = compute_fid_from_tensors(real_images, ddim_imgs, device=device)
        print(f"  FID = {ddim_fid:.2f}")

        # Save sample grid
        grid_path = os.path.join(args.results_dir, f"ddim_steps{steps}_samples.png")
        save_sample_grid(ddim_imgs[:64], grid_path, nrow=8,
                         title=f"DDIM (steps={steps}, FID={ddim_fid:.1f})")

        results.append({
            "sampler": "DDIM",
            "steps": steps,
            "nfe": steps,
            "fid": round(ddim_fid, 2),
            "wall_clock_s": round(ddim_time, 2),
        })

        # --- DDPM (only at steps=1000 which equals T) ---
        if steps == args.T:
            print(f"\n[DDPM T={args.T}] Generating {args.n_samples} samples...")
            ddpm_imgs, ddpm_time, ddpm_nfe = run_sampling(
                "DDPM", model, ddpm, ddim, shape, args.T, args.batch_size
            )
            print(f"  Generated in {ddpm_time:.1f}s, NFE={ddpm_nfe}")
            print(f"  Computing FID...")
            ddpm_fid = compute_fid_from_tensors(real_images, ddpm_imgs, device=device)
            print(f"  FID = {ddpm_fid:.2f}")

            grid_path = os.path.join(args.results_dir, "ddpm_samples.png")
            save_sample_grid(ddpm_imgs[:64], grid_path, nrow=8,
                             title=f"DDPM (T={args.T}, FID={ddpm_fid:.1f})")

            results.append({
                "sampler": "DDPM",
                "steps": args.T,
                "nfe": args.T,
                "fid": round(ddpm_fid, 2),
                "wall_clock_s": round(ddpm_time, 2),
            })

    # Save metrics
    save_metrics_json(results, os.path.join(args.results_dir, "metrics.json"))
    save_metrics_csv(results, os.path.join(args.results_dir, "metrics.csv"))
    plot_fid_vs_nfe(results, os.path.join(args.results_dir, "fid_vs_nfe.png"))
    plot_time_vs_nfe(results, os.path.join(args.results_dir, "time_vs_nfe.png"))

    print("\n=== Summary ===")
    print(f"{'Sampler':<8} {'Steps':>6} {'NFE':>6} {'FID':>8} {'Time(s)':>10}")
    print("-" * 44)
    for r in sorted(results, key=lambda x: (x["sampler"], x["steps"])):
        print(f"{r['sampler']:<8} {r['steps']:>6} {r['nfe']:>6} {r['fid']:>8.2f} {r['wall_clock_s']:>10.1f}")

    print(f"\nResults saved to: {args.results_dir}/")


if __name__ == "__main__":
    main()
