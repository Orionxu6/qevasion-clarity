#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 28_cross_question python -m study.shuffle
for fold in 0 1 2 3 4; do
  for mode in first chunk repeat; do
    step "fold$fold""_$mode" python -m study.engine "$mode" 42 --fold "$fold"
  done
done
step 26_repredict python -m study.fold_external
