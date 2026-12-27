#!/usr/bin/env bash
# Linux or WSL, with access to both datasets and the public model files.
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
bash prepare.sh
bash run_linear.sh
step near_overlap python -m study.leakage
step length_only python -m study.length_only
step 34_position python -m study.position fit
bash run_qe.sh
bash run_phase2.sh
bash run_large_suite.sh
bash run_seven.sh
python -m study.summarize
python -m study.release
python verify_report.py report-new
echo "Done. Private per-row results are in results/selected/. No upload is performed."
