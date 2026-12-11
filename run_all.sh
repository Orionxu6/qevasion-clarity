#!/usr/bin/env bash
# Full pipeline: data -> EDA -> baselines -> RoBERTa (single/dual/chunk) -> transfer -> tables.
# Every step logs to results/logs/. Re-running starts from scratch (except cached HF downloads).
set -uo pipefail
cd "$(dirname "$0")"
source ./env.sh
source "${VENV:-.venv}/bin/activate"
LOG=results/logs; mkdir -p "$LOG" results/env
SEEDS="13 42 87"
step() { name=$1; shift; echo "=== $(date +%T) $name"; "$@" > "$LOG/$name.log" 2>&1; rc=$?;
         echo "=== $(date +%T) $name exit=$rc"; tail -n 3 "$LOG/$name.log"; return $rc; }

{ date; uname -a; nvidia-smi; python -V; pip freeze; } > results/env/environment.txt 2>&1
step 01_data      python -m src.data            || exit 1
step 02_eda       python -m src.eda
step 02b_profile  python -m src.profile_fields
step 03_tfidf     python -m src.tfidf           || exit 1
for s in $SEEDS; do
  extra=""; [ "$s" = 42 ] && extra="--save_model"
  step 04_single_s$s python -m src.roberta --task qevasion --mode single --seed $s $extra
done
for s in $SEEDS; do step 05_dual_s$s python -m src.roberta --task qevasion --mode dual --seed $s; done
for s in $SEEDS; do step 05b_evasion_s$s python -m src.roberta --task qevasion --mode evasion --seed $s; done
step 06_chunk_s42 python -m src.roberta --task qevasion --mode chunk --seed 42
step 06b_single_cw_s42 python -m src.roberta --task qevasion --mode single --seed 42 --class_weight
if [ -f results/data/wgm_test.jsonl ]; then
  step 07_transfer_tfidf   python -m src.transfer_tfidf
  step 08_transfer_direct  python -m src.roberta --task transfer --load results/models/qevasion_single_s42
  step 09_transfer_retrain python -m src.roberta --task wgm --seed 42
else
  echo "WildGuardMix not available (see results/logs/01_data.log): transfer skipped"
fi
step 10_summarize python -m src.summarize
step 11_analysis  python -m src.analysis
step 11b_error_analysis python -m src.error_analysis
echo "ALL DONE $(date +%T)"
