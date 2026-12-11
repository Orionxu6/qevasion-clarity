"""Aggregate all metrics into report tables (results/tables/*.csv, results/summary.json).
Usage: python -m src.summarize
"""
import glob
import os

import numpy as np
import pandas as pd

from .common import CLARITY, EVASION, RESULTS, load_json, log, save_json

T = os.path.join(RESULTS, "tables")


def ms(vals):
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)


def main():
    os.makedirs(T, exist_ok=True)
    S = {}
    tf = load_json(os.path.join(RESULTS, "qevasion", "metrics_tfidf.json"))
    rows = []
    for k, v in tf.items():
        if not isinstance(v, dict) or "test" not in v:
            continue
        t = v["test"]
        rows.append({"model": k, "accuracy": t["accuracy"], "macro_p": t["macro_precision"],
                     "macro_r": t["macro_recall"], "macro_f1": t["macro_f1"],
                     "val_macro_f1": v["val"]["macro_f1"],
                     "lenient_macro_f1": (v.get("test_lenient") or {}).get("macro_f1"), "n_runs": 1})
    runs = {}
    for f in glob.glob(os.path.join(RESULTS, "qevasion", "qevasion_*_s*", "metrics.json")):
        m = load_json(f)
        runs.setdefault(m["config"]["mode"], []).append(m)
    S["roberta_runs"] = {}
    for mode, lst in runs.items():
        if mode == "evasion":  # evasion-only head: no direct clarity prediction (extension table only)
            S["roberta_runs"][mode] = {"seeds": sorted(r["config"]["seed"] for r in lst),
                                       "evasion_macro_f1": ms([r["test"]["evasion"]["macro_f1"] for r in lst]),
                                       "evasion_lenient_macro_f1": ms([r["test"]["evasion_lenient"]["macro_f1"] for r in lst]),
                                       "clarity_via_evasion_f1": ms([r["test"]["clarity_via_evasion"]["macro_f1"] for r in lst]),
                                       "macro_f1": (None, None), "consistency": (None, None)}
            continue
        agg = {}
        for key, path in [("accuracy", ("clarity", "accuracy")), ("macro_p", ("clarity", "macro_precision")),
                          ("macro_r", ("clarity", "macro_recall")), ("macro_f1", ("clarity", "macro_f1")),
                          ("lenient_macro_f1", ("clarity_lenient", "macro_f1")),
                          ("evasion_macro_f1", ("evasion", "macro_f1")),
                          ("evasion_lenient_macro_f1", ("evasion_lenient", "macro_f1")),
                          ("clarity_via_evasion_f1", ("clarity_via_evasion", "macro_f1")),
                          ("consistency", ("consistency", "agree_rate"))]:
            vals = [r["test"].get(path[0], {}).get(path[1]) if isinstance(r["test"].get(path[0]), dict) else None
                    for r in lst]
            agg[key] = ms(vals)
        agg["val_macro_f1"] = ms([r["val"]["clarity"]["macro_f1"] for r in lst])
        agg["seeds"] = sorted(r["config"]["seed"] for r in lst)
        agg["train_secs"] = ms([r["train_info"]["train_secs"] for r in lst])
        agg["per_seed"] = {r["config"]["seed"]: {"clarity_f1": r["test"]["clarity"]["macro_f1"],
                                                 "evasion_f1": r["test"].get("evasion", {}).get("macro_f1")}
                           for r in lst}
        S["roberta_runs"][mode] = agg
        rows.append({"model": f"roberta_{mode}", "accuracy": agg["accuracy"][0], "macro_p": agg["macro_p"][0],
                     "macro_r": agg["macro_r"][0], "macro_f1": agg["macro_f1"][0],
                     "macro_f1_std": agg["macro_f1"][1], "val_macro_f1": agg["val_macro_f1"][0],
                     "lenient_macro_f1": agg["lenient_macro_f1"][0], "n_runs": len(lst)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(T, "table3_overall.csv"), index=False)
    log("\n" + t3.round(4).to_string(index=False))

    # extension table: single vs dual vs chunk
    ext = []
    for mode in ["single", "single_cw", "evasion", "dual", "chunk"]:
        if mode in S["roberta_runs"]:
            a = S["roberta_runs"][mode]
            ext.append({"mode": mode, "n_seeds": len(a["seeds"]),
                        "clarity_f1_mean": a["macro_f1"][0], "clarity_f1_std": a["macro_f1"][1],
                        "evasion_f1_mean": a["evasion_macro_f1"][0], "evasion_f1_std": a["evasion_macro_f1"][1],
                        "evasion_lenient_f1": a["evasion_lenient_macro_f1"][0],
                        "clarity_via_evasion_f1": a["clarity_via_evasion_f1"][0],
                        "consistency": a["consistency"][0]})
    pd.DataFrame(ext).to_csv(os.path.join(T, "table_extension.csv"), index=False)

    # best model per-class (table 4): selected on validation only -- the mode with the best mean
    # val clarity F1, then its best-val seed (same rule as src/analysis.py)
    cands = [m for m in S["roberta_runs"] if m != "evasion"]
    val_mean = {m: float(np.mean([r["val"]["clarity"]["macro_f1"] for r in runs[m]])) for m in cands}
    best_mode = max(val_mean, key=val_mean.get) if cands else None
    if best_mode:
        best_run = max(runs[best_mode], key=lambda r: r["val"]["clarity"]["macro_f1"])
        pc = best_run["test"]["clarity"]["per_class"]
        t4 = pd.DataFrame([{"class": c, "support": pc[c]["support"], "precision": pc[c]["precision"],
                            "recall": pc[c]["recall"], "f1": pc[c]["f1"]} for c in CLARITY])
        t4.to_csv(os.path.join(T, "table4_per_class.csv"), index=False)
        S["best_model"] = {"mode": best_mode, "seed": best_run["config"]["seed"], "val_mean_clarity_f1": val_mean}

    # transfer (table 7)
    tr = {}
    p = os.path.join(RESULTS, "transfer", "metrics_transfer_tfidf.json")
    if os.path.exists(p):
        m = load_json(p)
        for k in ["majority", "direct_tfidf", "retrain_tfidf"]:
            tr[k] = m[k]["test"]
    for name, sub in [("direct_roberta", "direct_roberta"), ("retrain_roberta", "wgm_retrain_s42")]:
        p = os.path.join(RESULTS, "transfer", sub, "metrics.json")
        if os.path.exists(p):
            tr[name] = load_json(p)["test"]
    t7 = pd.DataFrame([{"setting": k, "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
                        "refusal_f1": v["per_class"]["refusal"]["f1"]} for k, v in tr.items()])
    t7.to_csv(os.path.join(T, "table7_transfer.csv"), index=False)
    S["transfer"] = {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]} for k, v in tr.items()}
    save_json(S, os.path.join(RESULTS, "summary.json"))
    log("summary written")


if __name__ == "__main__":
    main()
