#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 21_budget_draws python -m study.frozen prepare
step 22_main_zero python -m study.frozen main
step 23_frozen_features python -m study.frozen features
step 24_frozen_probes python -m study.frozen fit
step 33_tight_probes python -m study.frozen tight
step 31_space_readouts python -m study.subspace fit
step 32_space_tables python -m study.subspace report
if [[ "${1:-}" == complete ]]; then
  step 25_scale_zero python -m study.frozen scale
fi
