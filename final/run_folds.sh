#!/usr/bin/env bash
source ./runtime.sh
step 06_splits python -m study.splits
for fold in 0 1 2 3 4; do
    for mode in single dual hier; do
        step "fold$fold""_$mode" python -m study.engine "$mode" 42 --fold "$fold"
    done
done
bash run_window_folds.sh
