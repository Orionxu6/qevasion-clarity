#!/usr/bin/env bash
# Run once the 27 QEvasion jobs have completed. Each step can be resumed.
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
step 06_splits python -m study.splits
step 06a_metadata python -m study.metadata
step 06b_units python -m study.test_units
sha256sum -c configs/expected-splits.sha256 | tee results/checks/same_split.txt
step 09_main_choice python -m study.choice main
step 09a_spans python -m study.windows check
step 09b_fixed_window python -m study.windows main
step 10_direct python -m study.diagnose direct
step 11_natural python -m study.diagnose main
bash run_extensions.sh
step 12_paired python -m study.diagnose paired
bash run_folds.sh
bash run_source.sh
bash run_transfer.sh
echo "Main, paired, five-fold and cross-domain experiments finished at $(date -Is)"
