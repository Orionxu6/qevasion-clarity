#!/usr/bin/env bash
# Linux x86_64 or WSL2, NVIDIA CUDA 12.6 driver or newer. Versions used in results/env.
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
VENV=${VENV:-.venv}
[[ -x "$VENV/bin/python" ]] || uv venv --python 3.11 "$VENV"
source "$VENV/bin/activate"
mkdir -p results/env
pattern="^(filelock|markupsafe|nvidia-cublas-cu12|setuptools|torch|triton)=="
grep -Ev "$pattern" requirements-lock.txt > results/env/pypi.txt
grep -E "$pattern" requirements-lock.txt > results/env/cu126.txt
# The full transitive closure is pinned. Resolve each wheel only against the upstream it came from.
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --index-url https://pypi.org/simple -r results/env/pypi.txt
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cu126 -r results/env/cu126.txt
uv pip check --python "$VIRTUAL_ENV/bin/python"
uv pip freeze --python "$VIRTUAL_ENV/bin/python" > results/env/installed.txt
diff -u requirements-lock.txt results/env/installed.txt
python -c 'import torch, transformers; assert torch.cuda.is_available(); print("PyTorch", torch.__version__, "Transformers",transformers.__version__, torch.cuda.get_device_name(0))'
