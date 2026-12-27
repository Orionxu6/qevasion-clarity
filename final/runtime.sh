#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
source "${VENV:-.venv}/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p results/{logs,env,checks,tables}
step() {
  local name=$1
  shift
  local marker="results/logs/$name.done"
  if [[ -e "$marker" ]]; then echo "skip completed $name"; return 0; fi
  echo "$(date -Is) START $name"
  local t0=$SECONDS
  if "$@" >"results/logs/$name.log" 2>&1; then
    printf '%s\t%s\t%d\n' "$name" "$(date -Is)" "$((SECONDS-t0))" > "$marker"
    cat "$marker"
    tail -n 3 "results/logs/$name.log"
  else
    local rc=$?
    echo "$(date -Is) FAILED $name rc=$rc" >&2
    tail -n 28 "results/logs/$name.log" >&2
    exit "$rc"
  fi
}
