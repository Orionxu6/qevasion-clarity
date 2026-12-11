#!/usr/bin/env bash
# Reproducibility check: re-run TF-IDF and RoBERTa single-head seed 42 from scratch in a separate
# copy of the code (results of the main run are never touched) and compare the test metrics.
set -uo pipefail
cd "$(dirname "$0")"
source ./env.sh
source "${VENV:-.venv}/bin/activate"
MAIN=$(pwd)
WORK=$(mktemp -d /tmp/qc_repro.XXXX)
cp -r src configs env.sh "$WORK"/
mkdir -p "$WORK/results/data" "$MAIN/results/logs"
cp results/data/qevasion_*.jsonl "$WORK/results/data/"
cd "$WORK"
python -m src.tfidf > "$MAIN/results/logs/12_repro_tfidf.log" 2>&1
python -m src.roberta --task qevasion --mode single --seed 42 > "$MAIN/results/logs/12_repro_single.log" 2>&1
python - "$MAIN" "$WORK" <<'PY'
import json, sys
main, work = sys.argv[1], sys.argv[2]
L = lambda root, p: json.load(open(f"{root}/results/{p}"))
a, b = L(main, "qevasion/metrics_tfidf.json"), L(work, "qevasion/metrics_tfidf.json")
c, d = L(main, "qevasion/qevasion_single_s42/metrics.json"), L(work, "qevasion/qevasion_single_s42/metrics.json")
k = a["best_tfidf"]
rep = {"tfidf_best": k, "tfidf_run1": a[k]["test"]["macro_f1"], "tfidf_run2": b[k]["test"]["macro_f1"],
       "roberta_single_s42_run1": c["test"]["clarity"]["macro_f1"],
       "roberta_single_s42_run2": d["test"]["clarity"]["macro_f1"],
       "note": "run2 is a fresh run in a separate copy; GPU kernels are not bit-deterministic"}
json.dump(rep, open(f"{main}/results/repro_check.json", "w"), indent=2); print(rep)
PY
rm -rf "$WORK"
