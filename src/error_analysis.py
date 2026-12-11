"""Error analysis required by the lab slides: (1) do errors depend on answer length?
(2) are minority classes sacrificed? (3) ten annotated error cases, each explained with the
TF-IDF + LR weights (which n-grams push the linear model towards its prediction) and the
class probabilities of the RoBERTa model selected on validation.

Usage: python -m src.error_analysis   (after src.analysis)
Outputs: results/analysis/error_cases.csv, results/analysis/error_analysis.json,
         results/figures/fig_error_length.png
"""
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import FIG, OUT, Q, runs, token_lengths
from .common import C2I, CLARITY, load_json, log, metrics, save_json
from .data import load_split
from .tfidf import joined

# ten test cases chosen by reading the misclassifications of the selected model; error type in Chinese
CASES = [
    ("test-212", "隐式回答"),
    ("test-119", "标签边界模糊（多子问题共享回答）"),
    ("test-299", "标签边界模糊（多子问题共享回答）"),
    ("test-32", "明确拒答被铺垫稀释"),
    ("test-71", "明确拒答（声称不知）"),
    ("test-300", "明确拒答（要求澄清）"),
    ("test-83", "主题转移（答非所问）"),
    ("test-90", "长而空泛的开场"),
    ("test-48", "部分回答（改写问题后作答）"),
    ("test-224", "数据噪声（回答混入版面文字）"),
]
BINS = [0, 128, 256, 512, 10 ** 6]
BIN_NAMES = ["≤128", "129–256", "257–512", ">512"]


def explain_tfidf(pipe, text, towards, against, k=5):
    """n-grams with the largest contribution to logit(towards) - logit(against) for one sample."""
    vec = pipe.named_steps["tfidf"]
    lr = pipe.named_steps["lr"]
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    cls = list(lr.classes_)
    w = lr.coef_[cls.index(towards)] - lr.coef_[cls.index(against)]
    idx = x.indices
    contrib = x.data * w[idx]
    order = np.argsort(contrib)[::-1]
    pos = [(names[idx[i]], round(float(contrib[i]), 3)) for i in order[:k] if contrib[i] > 0]
    margin = float((x @ w)[0] + (lr.intercept_[cls.index(towards)] - lr.intercept_[cls.index(against)]))
    return pos, margin


def main():
    A = load_json(os.path.join(OUT, "analysis.json"))
    sel = A["model_selection"]
    bm, bs = sel["best_mode"], sel["best_seed"]
    te = load_split("qevasion_test")
    te["tok_len"] = token_lengths(te)
    te["bin"] = pd.cut(te["tok_len"], BINS, labels=BIN_NAMES)
    gold = te["clarity_gold"].values

    tfm = load_json(os.path.join(Q, "metrics_tfidf.json"))
    best_tf = tfm["best_tfidf"]
    tf_te = pd.read_csv(os.path.join(Q, best_tf, "predictions_test.csv"))
    with open(os.path.join(Q, best_tf, "model.pkl"), "rb") as f:
        pipe = pickle.load(f)
    best = pd.read_csv(os.path.join(Q, f"qevasion_{bm}_s{bs}", "predictions_test.csv"))
    assert (best["uid"].values == te["uid"].values).all() and (tf_te["uid"].values == te["uid"].values).all()
    preds = {"TF-IDF": tf_te["pred"].values, f"RoBERTa-{bm}-s{bs}": best["pred_clarity"].values}
    if os.path.isdir(os.path.join(Q, "qevasion_chunk_s42")):
        preds["RoBERTa-chunk-s42"] = pd.read_csv(os.path.join(Q, "qevasion_chunk_s42", "predictions_test.csv"))["pred_clarity"].values
    R = {}

    # (1) errors vs. answer length
    by_len = []
    for name, p in preds.items():
        err = p != gold
        for b in BIN_NAMES:
            m = (te["bin"] == b).values
            l2i = {l: i for i, l in enumerate(CLARITY)}
            mf = metrics([l2i[g] for g in gold[m]], [l2i[x] for x in p[m]], CLARITY)
            by_len.append({"model": name, "bin": b, "n": int(m.sum()), "error_rate": float(err[m].mean()),
                           "macro_f1": mf["macro_f1"],
                           "share_ambivalent": float((gold[m] == "Ambivalent").mean())})
    R["by_length"] = by_len
    p = preds[f"RoBERTa-{bm}-s{bs}"]
    err = p != gold
    R["len_correct_vs_error"] = {"correct_median": float(np.median(te["tok_len"][~err])),
                                 "error_median": float(np.median(te["tok_len"][err])),
                                 "correct_mean": float(te["tok_len"][~err].mean()),
                                 "error_mean": float(te["tok_len"][err].mean())}
    dirs = {}
    for g in CLARITY:
        for q in CLARITY:
            m = (gold == g) & (p == q)
            if m.sum():
                dirs[f"{g} -> {q}"] = {"n": int(m.sum()), "median_tokens": float(np.median(te["tok_len"][m]))}
    R["direction_lengths"] = dirs

    # (2) are minority classes sacrificed? per-class recall / precision of every model (seed means)
    rows = []
    def add(name, plist):
        rec = {c: [] for c in CLARITY}; prec = {c: [] for c in CLARITY}
        for pp in plist:
            for c in CLARITY:
                tp = ((pp == c) & (gold == c)).sum()
                rec[c].append(tp / (gold == c).sum()); prec[c].append(tp / max((pp == c).sum(), 1))
        rows.append({"model": name, **{f"recall_{c}": float(np.mean(rec[c])) for c in CLARITY},
                     **{f"precision_{c}": float(np.mean(prec[c])) for c in CLARITY}})
    add("majority", [np.array(["Ambivalent"] * len(gold))])
    add("TF-IDF", [preds["TF-IDF"]])
    for mode in ["single", "single_cw", "dual", "chunk"]:
        r = runs(mode)
        if r:
            add(f"RoBERTa-{mode}", [x[2]["pred_clarity"].values for x in r])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "per_class_recall_precision.csv"), index=False)
    R["recall_precision"] = rows

    # (3) ten cases with TF-IDF weight explanations
    cases = []
    for uid, etype in CASES:
        i = int(np.where(te["uid"].values == uid)[0][0])
        row, b, t = te.iloc[i], best.iloc[i], tf_te.iloc[i]
        g, pb, pt = row["clarity_gold"], b["pred_clarity"], t["pred"]
        text = joined(te.iloc[[i]])[0]
        # why does TF-IDF prefer its own prediction over the gold label (or, if it is right,
        # over the RoBERTa prediction)?
        other = g if pt != g else pb
        feats, margin = explain_tfidf(pipe, text, C2I[pt], C2I[other]) if pt != other else ([], 0.0)
        cases.append({"uid": uid, "error_type": etype, "gold": g, "evasion_gold": row["evasion_gold"],
                      "annotators": row["ann_evasion"], "pred": pb,
                      **{f"p_{c}": round(float(b[f"p_clarity_{c}"]), 3) for c in CLARITY},
                      "tfidf_pred": pt, "tfidf_vs": other, "tfidf_margin": round(margin, 3),
                      "tfidf_top_ngrams": "; ".join(f"{n} (+{v})" for n, v in feats),
                      "tok_len": int(row["tok_len"]), "question": row["text_a"],
                      "answer": row["text_b"]})
        assert pb != g, f"{uid} is not misclassified by the selected model"
    pd.DataFrame(cases).to_csv(os.path.join(OUT, "error_cases.csv"), index=False)
    R["cases"] = [{k: v for k, v in c.items() if k not in ("answer",)} for c in cases]
    R["selected_model"] = f"{bm}_s{bs}"
    save_json(R, os.path.join(OUT, "error_analysis.json"))

    # figure: error rate by length bucket
    df = pd.DataFrame(by_len)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    piv = df.pivot(index="bin", columns="model", values="error_rate").reindex(BIN_NAMES)
    piv.plot(kind="bar", ax=axes[0], rot=0, color=["#9AA3B5", "#2853B8", "#E07A2E"][:piv.shape[1]], width=0.8)
    n = df.groupby("bin")["n"].first().reindex(BIN_NAMES)
    axes[0].set_xticklabels([f"{b}\n(n={n[b]})" for b in BIN_NAMES])
    axes[0].set_ylabel("Test error rate"); axes[0].set_xlabel("RoBERTa tokens (question + answer)")
    axes[0].set_title("Error rate by input length"); axes[0].legend(frameon=False, fontsize=8)
    sh = df.groupby("bin")["share_ambivalent"].first().reindex(BIN_NAMES)
    axes[1].bar(BIN_NAMES, sh.values, color="#8FA8DC")
    for x_, v in enumerate(sh.values):
        axes[1].text(x_, v + 0.01, f"{v:.0%}", ha="center", fontsize=9)
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Share of Ambivalent (gold)")
    axes[1].set_title("Gold label mix by input length"); axes[1].set_xlabel("RoBERTa tokens (question + answer)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_error_length.png"), dpi=200); plt.close(fig)
    log(f"error analysis: {len(cases)} cases, length buckets {BIN_NAMES}")


if __name__ == "__main__":
    main()
