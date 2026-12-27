#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 08_large python -m study.checkpoint large
step 15_mnli_checkpoint python -m study.checkpoint mnli
# Reproduce exactly the completed single-head fits, in observed launch order.
for seed in 42 13; do
    for size in base large mnli; do
        step "scale_${size}_single_s${seed}" python -m study.engine single "$seed" --scale "$size"
    done
done
step scale_base_single_s87 python -m study.engine single 87 --scale base
