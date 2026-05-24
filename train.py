"""Train DDPM on CIFAR-10."""
import os
import argparse
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.model import UNet
from src.ddpm import DDPM
from src.data import get_cifar10_loaders
from src.utils import save_checkpoint, save_sample_grid, plot_loss_curve

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    train_loader, _ = get_cifar10_loaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers
    )

    model = UNet(in_channels=3).to(device)
    ddpm = DDPM(T=args.T, device=device)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    start_epoch = 0
    if args.resume:
        from src.utils import load_checkpoint
        start_epoch, _ = load_checkpoint(model, args.resume, device)
        print(f"Resumed from epoch {start_epoch}")

    all_losses = []

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for x0, _ in pbar:
            x0 = x0.to(device)
            loss = ddpm.p_losses(model, x0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            all_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            ckpt_path = os.path.join(args.checkpoint_dir, f"ddpm_epoch{epoch+1}.pt")
            save_checkpoint(model, optimizer, epoch + 1, avg_loss, ckpt_path)
            # Also save as best/latest
            save_checkpoint(model, optimizer, epoch + 1, avg_loss,
                            os.path.join(args.checkpoint_dir, "ddpm_latest.pt"))
            print(f"  Checkpoint saved: {ckpt_path}")

        # Generate samples every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.no_grad():
                samples = ddpm.sample(model, shape=(16, 3, 32, 32), show_progress=True)
            grid_path = os.path.join(args.results_dir, f"samples_epoch{epoch+1}.png")
            save_sample_grid(samples, grid_path, nrow=4, title=f"DDPM Epoch {epoch+1}")
            print(f"  Samples saved: {grid_path}")

    plot_loss_curve(all_losses, os.path.join(args.results_dir, "training_loss.png"))
    print("Training complete.")


if __name__ == "__main__":
    main()
