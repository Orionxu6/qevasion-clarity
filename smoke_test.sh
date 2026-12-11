#!/usr/bin/env bash
# ~3 minute end-to-end check of every GPU code path on 48 samples (run before run_all.sh).
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
source "${VENV:-.venv}/bin/activate"
export SMOKE=1 TOKENIZERS_PARALLELISM=false
[ -f results/data/qevasion_test.jsonl ] || python -m src.data
python -m src.roberta --task qevasion --mode single --seed 42 --save_model
python -m src.roberta --task qevasion --mode dual --seed 42
python -m src.roberta --task qevasion --mode chunk --seed 42
python -m src.roberta --task qevasion --mode single --seed 42 --class_weight
if [ -f results/data/wgm_test.jsonl ]; then
  python -m src.roberta --task transfer --load results/models/qevasion_single_s42
  python -m src.roberta --task wgm --seed 42
fi
rm -rf results/qevasion/qevasion_* results/transfer/direct_roberta results/transfer/wgm_retrain_s42 results/models
echo "SMOKE TEST PASSED"
