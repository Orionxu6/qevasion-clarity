#!/usr/bin/env bash
source ./runtime.sh
step 06_splits python -m study.splits
bash run_frozen.sh
step old9k_base_s42 python -m study.engine base 42
for pct in 10 30 100; do
    for seed in 42 13 87; do
        for mode in base warm; do
            step "w$pct""_$mode""_s$seed" python -m study.engine "$mode" "$seed" --pct "$pct"
        done
    done
done
