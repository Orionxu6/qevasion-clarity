#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./runtime.sh
bash run_scale.sh
# No selection, extra inference or downstream transfer from the incomplete grid.
