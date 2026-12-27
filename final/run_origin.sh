#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 27_origin_format python -m study.origin check
step 27a_field_match python -m study.field_match
for seed in 42 13 87; do
  for head in clarity strategy; do
    step "origin_${head}_s$seed" python -m study.origin "$head" --seed "$seed"
  done
done
