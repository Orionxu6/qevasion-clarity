#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 15_source_split python -m study.source_control prepare
modes=$(python -m study.source_control modes)
for mode in $modes; do
  for seed in 42 13 87; do
    for arm in clean matched; do
      step "$arm""_$mode""_s$seed" python -m study.source_control train --arm "$arm" --seed "$seed" --mode "$mode"
    done
  done
done
# Only after the course URL-controlled study. Historical three-field inputs are not a main candidate.
bash run_origin.sh
