#!/usr/bin/env bash
# Create a virtual environment with CUDA PyTorch (Linux / WSL2 + NVIDIA GPU) using uv.
# Python 3.11 is used because the system Python may be too new for some wheels.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
VENV=${VENV:-.venv}
PYVER=${PYVER:-3.11}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}
nvidia-smi || { echo "nvidia-smi not found: GPU driver not visible in this shell"; exit 1; }
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[ -d "$VENV" ] || uv venv --python "$PYVER" "$VENV"
source "$VENV/bin/activate"
uv pip install "${TORCH_SPEC:-torch==2.14.1}" --index-url "$TORCH_INDEX"
uv pip install -r requirements.txt
python - <<'PY'
import torch, transformers, sklearn
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__, "sklearn", sklearn.__version__)
PY
echo "setup done"
