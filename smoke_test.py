"""Verify one forward pass and one sampling step without crashing."""
import torch
from src.model import UNet
from src.ddpm import DDPM
from src.ddim import DDIM
from src.data import get_cifar10_loaders

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# Data
loader, _ = get_cifar10_loaders(batch_size=4, num_workers=0)
x0, _ = next(iter(loader))
x0 = x0[:4].to(device)
print(f"Batch shape: {x0.shape}")

# Model + DDPM
model = UNet(in_channels=3).to(device)
ddpm = DDPM(T=10, device=device)

# Forward / loss
loss = ddpm.p_losses(model, x0)
print(f"Training loss: {loss.item():.4f}")

# DDPM sample (2 steps)
x_ddpm = ddpm.sample(model, shape=(2, 3, 32, 32), show_progress=False)
print(f"DDPM sample shape: {x_ddpm.shape}, range: [{x_ddpm.min():.2f}, {x_ddpm.max():.2f}]")

# DDIM sample
ddim = DDIM(ddpm, eta=0.0)
x_ddim = ddim.sample(model, shape=(2, 3, 32, 32), num_steps=5, show_progress=False)
print(f"DDIM sample shape: {x_ddim.shape}, range: [{x_ddim.min():.2f}, {x_ddim.max():.2f}]")

print("\nSmoke test PASSED.")
