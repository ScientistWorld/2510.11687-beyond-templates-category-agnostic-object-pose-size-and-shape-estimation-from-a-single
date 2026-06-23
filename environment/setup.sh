#!/bin/bash
set -e

python3 -m pip install --upgrade pip
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install uv
fi

uv pip install --system \
  numpy \
  scipy \
  tqdm \
  transformers \
  huggingface_hub \
  safetensors \
  torch==2.4.1 torchvision==0.19.1 --extra-index-url https://download.pytorch.org/whl/cu124
