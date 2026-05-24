#!/usr/bin/env bash
# Reproduce all main figures and tables.
# Assumes a CUDA-enabled GPU and the conda environment with PyTorch.
set -e

echo "=== Step 0: Smoke test ==="
python smoke_test.py

echo ""
echo "=== Step 1: Train DDPM ==="
python train.py \
    --epochs 200 \
    --batch_size 128 \
    --lr 2e-4 \
    --T 1000 \
    --checkpoint_dir checkpoints \
    --results_dir results \
    --data_dir data

echo ""
echo "=== Step 2: Evaluate DDPM vs. DDIM (step-count sweep) ==="
python evaluate.py \
    --checkpoint checkpoints/ddpm_latest.pt \
    --results_dir results \
    --data_dir data \
    --T 1000 \
    --n_samples 2000 \
    --batch_size 64 \
    --steps 10 20 50 100 1000

echo ""
echo "=== Done! ==="
echo "Outputs:"
echo "  checkpoints/ddpm_latest.pt  - trained model"
echo "  results/                    - figures, metrics, sample grids"
