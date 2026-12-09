#!/usr/bin/env bash
# setup_env.sh — create and populate the eeg-ssm conda environment
# Run from the repo root on a Linux/WSL2 system with CUDA available.
# mamba-ssm requires CUDA; it will NOT install correctly on Windows native.

set -e

ENV_NAME="eeg-ssm"
PYTHON_VERSION="3.10"

echo "==> Creating conda environment: ${ENV_NAME} (Python ${PYTHON_VERSION})"
conda create -n "${ENV_NAME}" python="${PYTHON_VERSION}" -y

echo "==> Activating environment"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo "==> Installing PyTorch (CUDA 12.1 — adjust if your CUDA version differs)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing mamba-ssm and causal-conv1d"
pip install mamba-ssm causal-conv1d

echo "==> Installing project dependencies"
pip install -r requirements.txt

echo ""
echo "Done. Activate with:  conda activate ${ENV_NAME}"
