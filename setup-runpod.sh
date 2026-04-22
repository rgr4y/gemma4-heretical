#!/usr/bin/env bash
# One-shot setup for RunPod (or any CUDA box with Python 3.10+).
# Run once after pod starts, then use ./abliterate-any as normal.
#
# Usage:
#   git clone https://github.com/pmarreck/gemma4-heretical
#   cd gemma4-heretical
#   ./setup-runpod.sh
#   ./abliterate-any <model> --cuda

set -euo pipefail

echo "=== RunPod / CUDA Setup ==="
echo ""

# --- Verify Python ---
if ! command -v python3 &>/dev/null && ! command -v python &>/dev/null; then
  echo "ERROR: Python not found. Use a template with Python 3.10+." >&2
  exit 1
fi

PYTHON=$(command -v python3 || command -v python)
PY_VERSION=$($PYTHON --version 2>&1 | grep -oP '\d+\.\d+')
echo "Python:       $PYTHON ($PY_VERSION)"

# --- Verify CUDA ---
if command -v nvidia-smi &>/dev/null; then
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
  echo "GPU:          $GPU_NAME ($GPU_MEM)"
else
  echo "WARNING: nvidia-smi not found. CUDA may not be available."
fi
echo ""

# --- Install dependencies ---
echo "Installing heretic-llm + dependencies..."
pip install --break-system-packages -q heretic-llm 2>&1 | tail -3

echo "Upgrading transformers for Qwen3.5/newer architectures..."
pip install --break-system-packages -q "transformers>=5.0" "huggingface-hub>=1.0" filelock 2>&1 | tail -3

echo "Installing CUDA acceleration packages..."
pip install --break-system-packages -q bitsandbytes flash-attn 2>&1 | tail -3

echo ""

# --- Verify ---
echo "Verifying installation..."
$PYTHON -c "import heretic; print(f'  heretic-llm OK')"
$PYTHON -c "import transformers; print(f'  transformers {transformers.__version__} OK')"
$PYTHON -c "import torch; print(f'  torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
$PYTHON -c "import bitsandbytes; print(f'  bitsandbytes OK')" 2>/dev/null || echo "  bitsandbytes: failed (optional)"
$PYTHON -c "import flash_attn; print(f'  flash-attn OK')" 2>/dev/null || echo "  flash-attn: failed (optional)"

echo ""
echo "=== Ready ==="
echo ""
echo "Examples:"
echo "  ./abliterate-any Jackrong/Qwen3.5-9B-Claude-4.6-Opus-Reasoning-Distilled-v2 --cuda"
echo "  ./abliterate-any hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled --cuda"
echo "  ./abliterate-any hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled --cuda --load bnb_4bit"
echo ""
