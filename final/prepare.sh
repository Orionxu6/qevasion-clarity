#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
{
  date -Is
  uname -smr
  python -V
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  python -c 'import torch; print("torch",torch.__version__, "cuda",torch.cuda.is_available(),torch.version.cuda);assert torch.cuda.is_available()'
} > results/env/environment.txt
uv pip freeze --python "$(command -v python)" > results/env/requirements-lock.txt
sha256sum notes/protocol.md notes/extension.md configs/default.json configs/datasets/*.json > results/env/protocol.sha256
step 01_data python -m src.data
sha256sum results/data/{qevasion,wgm}_{train,val,test}.jsonl > results/env/splits.sha256
step 02_fields python -m src.profile_fields
step 03_eda python -m src.eda
step 04_tfidf python -m src.tfidf
step 05_transfer_tfidf python -m src.transfer_tfidf
step 06_splits python -m study.splits
step 06a_metadata python -m study.metadata
step 06b_units python -m study.test_units
step 06c_groups python -m study.subgroups prepare
sha256sum -c configs/expected-splits.sha256 | tee results/checks/same_split.txt
echo "PREPARED $(date -Is)"
