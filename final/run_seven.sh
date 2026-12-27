#!/usr/bin/env bash
# Standalone replication. Use bash run_seven.sh prepare for CPU-only design checks.
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 08_large python -m study.checkpoint large
step 19_seven_design python -m study.seven_design
step 20_seven_check python -m study.seven_train check
if [[ "${1:-}" == prepare ]]; then exit 0; fi
for i in 1 2 3; do
  for mode in row group; do
    step "seven_${mode}_fold$i" python -m study.seven_train "$mode" --fold "$i" --max-windows "${MAX_WINDOWS:-10}"
  done
done
echo "Neural folds 1-3 of each seven-way split finished at $(date -Is)"

