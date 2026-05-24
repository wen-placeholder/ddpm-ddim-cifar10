# DDPM vs. DDIM: Reproducible Comparison on CIFAR-10

This repository provides a clean, reproducible implementation comparing DDPM (Denoising Diffusion Probabilistic Models) and DDIM (Denoising Diffusion Implicit Models) on CIFAR-10 (32×32 RGB, 3-channel).

## Setup

```bash
pip install -r requirements.txt
```

All major dependencies (PyTorch, torchvision, scipy, matplotlib, tqdm) are expected to already be installed in your environment.

---

## Reproduce All Results (One Command)

```bash
bash run_all.sh
```

This runs: smoke test → training → evaluation.

---

## Step-by-Step Reproduction

### 0. Smoke test
```bash
python smoke_test.py
```
Verifies a forward pass, training loss computation, DDPM sampling, and DDIM sampling all work correctly.

### 1. Train DDPM baseline
```bash
python train.py \
    --epochs 50 \
    --batch_size 128 \
    --lr 2e-4 \
    --T 1000 \
    --checkpoint_dir checkpoints \
    --results_dir results \
    --data_dir data
```
- Trains a U-Net on CIFAR-10 for 50 epochs.
- Saves checkpoints every 10 epochs to `checkpoints/`.
- Saves training loss plot and sample grids to `results/`.

Resume from a checkpoint:
```bash
python train.py --resume checkpoints/ddpm_latest.pt --epochs 50
```

### 2. Evaluate DDPM vs. DDIM (step-count sweep)
```bash
python evaluate.py \
    --checkpoint checkpoints/ddpm_latest.pt \
    --results_dir results \
    --T 1000 \
    --n_samples 2000 \
    --steps 10 20 50 100 1000
```
- Generates 2000 samples per configuration.
- Computes FID (Inception-v3 features), wall-clock time, and NFE.
- Saves sample grids, metrics JSON/CSV, and comparison plots to `results/`.

---

## Output Structure

```
gen_diff/
├── checkpoints/
│   ├── ddpm_epoch10.pt        # checkpoint every 10 epochs
│   ├── ...
│   └── ddpm_latest.pt         # most recent checkpoint
├── results/
│   ├── training_loss.png      # loss curve
│   ├── samples_epoch*.png     # training-time sample grids
│   ├── ddpm_samples.png       # DDPM sample grid (T=1000)
│   ├── ddim_steps*_samples.png # DDIM grids per step count
│   ├── fid_vs_nfe.png         # main comparison figure
│   ├── time_vs_nfe.png        # sampling speed figure
│   ├── metrics.json           # all metrics
│   └── metrics.csv            # same in CSV
└── src/
    ├── model.py               # U-Net architecture
    ├── ddpm.py                # DDPM forward process + sampler
    ├── ddim.py                # DDIM sampler
    ├── fid.py                 # FID computation
    ├── data.py                # CIFAR-10 dataloader
    └── utils.py               # plotting & checkpoint utilities
```

---

## Architecture Summary

| Component | Value |
|---|---|
| Model | U-Net |
| Image size | 32×32 × 3 channels |
| Base channels | 64 (mults: 1×, 2×, 4×) |
| Attention | 8×8 bottleneck |
| Diffusion steps T | 1000 |
| Beta schedule | Linear (1e-4 → 0.02) |
| Training objective | ε-prediction (MSE) |
| Optimizer | AdamW, lr=2e-4, cosine schedule |
| DDIM eta | 0.0 (deterministic) |

---

## Key Results

See `final_report.md` and `results/metrics.csv` for the full table.
The main finding: **DDIM at 50 steps achieves comparable FID to DDPM at 1000 steps with ~20× speedup**.
