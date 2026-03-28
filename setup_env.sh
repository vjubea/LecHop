#!/usr/bin/env bash
# One-time GPU + Python environment for project-group-99.
# Run from your SSH session (sudo will prompt for your password):
#   chmod +x setup_env.sh && ./setup_env.sh
#
# Afterward, always activate the venv before training:
#   source .venv/bin/activate
#   cd src && python train_cae.py

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "==> Installing system packages (python3-venv, portaudio for pyaudio)..."
sudo apt-get update -qq
sudo apt-get install -y python3.12-venv python3-pip portaudio19-dev

echo "==> Creating virtual environment at $ROOT/.venv ..."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip

echo "==> Installing PyTorch (CUDA 12.4 wheels) + requirements ..."
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r requirements.txt

echo ""
echo "Done."
echo "  source $ROOT/.venv/bin/activate"
echo "  cd $ROOT/src && python train_cae.py"
