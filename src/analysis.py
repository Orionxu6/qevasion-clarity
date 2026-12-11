"""Post-hoc analysis for the report: confusion matrices, length buckets, interview
leakage (seen vs unseen interviews in the HF test split), per-president results on the
validation split, label-hierarchy consistency, error-case candidates and transfer breakdowns.

Usage: python -m src.analysis   (after run_all.sh)
Outputs: results/analysis/*.csv|json, results/figures/fig_*.png
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .common import C2I, CLARITY, EVASION, EVASION_TO_CLARITY, RESULTS, load_json, log, metrics, save_json
from .data import load_split

OUT = os.path.join(RESULTS, "analysis")
FIG = os.path.join(RESULTS, "figures")
Q = os.path.join(RESULTS, "qevasion")
SHORT = {"Clear Reply": "Clear Reply", "Ambivalent": "Ambivalent", "Clear Non-Reply": "Clear Non-Reply"}


def f1(gold, pred, labels=CLARITY):
    l2i = {l: i for i, l in enumerate(labels)}
    return metrics([l2i[g] for g in gold], [l2i[p] for p in pred], labels)


def runs(mode):
    """All seed runs of a RoBERTa mode: list of (seed, metrics, test preds, val preds)."""
    out = []
    for d in sorted(glob.glob(os.path.join(Q, f"qevasion_{mode}_s*"))):
        m = load_json(os.path.join(d, "metrics.json"))
        out.append((m["config"]["seed"], m, pd.read_csv(os.path.join(d, "predictions_test.csv")),
                    pd.read_csv(os.path.join(d, "predictions_val.csv"))))
    return out


def token_lengths(df):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("roberta-base")
    return np.array([len(tok(q, a, truncation=False)["input_ids"]) for q, a in zip(df["text_a"], df["text_b"])])


def plot_cm(ax, cm, title):
    cm = np.array(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True)
    sns.heatmap(norm, annot=np.array([[f"{norm[i, j]:.2f}\n({int(cm[i, j])})" for j in range(3)] for i in range(3)]),
                fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=["CR", "AMB", "CNR"], yticklabels=["CR", "AMB", "CNR"], annot_kws={"fontsize": 9})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold"); ax.set_title(title, fontsize=10)


def main():
    os.makedirs(OUT, exist_ok=True)
    A = {}
    tr, va, te = load_split("qevasion_train"), load_split("qevasion_val"), load_split("qevasion_test")
    tf = load_json(os.path.join(Q, "metrics_tfidf.json"))
    best_tf = tf["best_tfidf"]
    tf_te = pd.read_csv(os.path.join(Q, best_tf, "predictions_test.csv"))
    tf_va = pd.read_csv(os.path.join(Q, best_tf, "predictions_val.csv"))
    R = {m: runs(m) for m in ["single", "single_cw", "dual", "chunk"]}
    R = {m: r for m, r in R.items() if r}
    EV = runs("evasion")  # evasion-only (single-task fine-grained) runs, used in the hierarchy analysis

    # model choice for the per-class table: best mean VALIDATION clarity F1 (never the test set)
    val_mean = {m: float(np.mean([x[1]["val"]["clarity"]["macro_f1"] for x in r])) for m, r in R.items()}
    best_mode = max(val_mean, key=val_mean.get)
    best_seed, best_m, best_te, best_va = max(R[best_mode], key=lambda x: x[1]["val"]["clarity"]["macro_f1"])
    A["model_selection"] = {"val_mean_clarity_f1": val_mean, "best_mode": best_mode, "best_seed": best_seed}
    pc = best_m["test"]["clarity"]["per_class"]
    t4 = pd.DataFrame([{"class": c, "support": pc[c]["support"], "precision": pc[c]["precision"],
                        "recall": pc[c]["recall"], "f1": pc[c]["f1"]} for c in CLARITY])
    t4.loc[len(t4)] = {"class": "Macro Average", "support": int(t4["support"].sum()),
                       "precision": best_m["test"]["clarity"]["macro_precision"],
                       "recall": best_m["test"]["clarity"]["macro_recall"],
                       "f1": best_m["test"]["clarity"]["macro_f1"]}
    t4.to_csv(os.path.join(OUT, "table4_best_by_val.csv"), index=False)

    # per-class F1 for every model (mean over seeds) -> which class gains most
    rows = [{"model": f"TF-IDF ({best_tf})", **{c: tf[best_tf]["test"]["per_class"][c]["f1"] for c in CLARITY}},
            {"model": "majority", **{c: tf["majority"]["test"]["per_class"][c]["f1"] for c in CLARITY}}]
    for m, r in R.items():
        rows.append({"model": f"RoBERTa-{m}", **{c: float(np.mean([x[1]["test"]["clarity"]["per_class"][c]["f1"]
                                                                   for x in r])) for c in CLARITY}})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "per_class_f1_all_models.csv"), index=False)

    # confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    plot_cm(axes[0], tf[best_tf]["test"]["confusion_matrix"], f"TF-IDF + LR ({best_tf.replace('tfidf_', '')})")
    # middle: the model selected on validation; right: a contrasting RoBERTa variant
    plot_cm(axes[1], best_m["test"]["clarity"]["confusion_matrix"], f"RoBERTa {best_mode} (seed {best_seed}, val-selected)")
    other_mode = "chunk" if best_mode != "chunk" else "single"
    other = max(R[other_mode], key=lambda x: x[1]["val"]["clarity"]["macro_f1"])
    plot_cm(axes[2], other[1]["test"]["clarity"]["confusion_matrix"], f"RoBERTa {other_mode} (seed {other[0]})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_confusion.png"), dpi=200); plt.close(fig)

    # test-set breakdowns: length and leakage (interviews also present in the training data)
    seen = set(pd.concat([tr, va])["group"])
    te["seen_interview"] = te["group"].isin(seen)
    te["tok_len"] = token_lengths(te)
    te["long"] = te["tok_len"] > 512
    preds = {"TF-IDF": tf_te["pred"].values}
    for m, r in R.items():
        for seed, _, p, _ in r:
            preds[f"{m}_s{seed}"] = p["pred_clarity"].values
    brk = []
    for name, p in preds.items():
        for col, vals in [("long", [False, True]), ("seen_interview", [True, False])]:
            for v in vals:
                msk = (te[col] == v).values
                r = f1(te.loc[msk, "clarity_gold"], p[msk])
                brk.append({"model": name, "split": f"{col}={v}", "n": int(msk.sum()),
                            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})
    brk = pd.DataFrame(brk)
    brk.to_csv(os.path.join(OUT, "test_breakdown_runs.csv"), index=False)
    brk["family"] = brk["model"].str.replace(r"_s\d+$", "", regex=True)
    agg = brk.groupby(["family", "split"]).agg(n=("n", "first"), macro_f1=("macro_f1", "mean"),
                                                 macro_f1_std=("macro_f1", "std"), accuracy=("accuracy", "mean"),
                                                 n_runs=("model", "count")).reset_index()
    agg.to_csv(os.path.join(OUT, "test_breakdown.csv"), index=False)
    A["test_long_share"] = float(te["long"].mean())
    A["test_seen_interview_share"] = float(te["seen_interview"].mean())
    A["test_dist_by_seen"] = te.groupby("seen_interview")["clarity_gold"].value_counts(normalize=True).round(3) \
        .unstack().to_dict(orient="index")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fams = [f for f in ["TF-IDF", "single", "single_cw", "dual", "chunk"] if f in set(agg["family"])]
    for ax, (col, labels) in zip(axes, [("long", {"long=False": "≤512 tokens", "long=True": ">512 tokens"}),
                                        ("seen_interview", {"seen_interview=True": "interview seen in train",
                                                            "seen_interview=False": "unseen interview"})]):
        sub = agg[agg["split"].isin(labels)].copy()
        sub["group"] = sub["split"].map(labels)
        piv = sub.pivot(index="family", columns="group", values="macro_f1").reindex(fams)
        err = sub.pivot(index="family", columns="group", values="macro_f1_std").reindex(fams).fillna(0)
        piv[list(labels.values())].plot(kind="bar", ax=ax, rot=0, yerr=err[list(labels.values())],
                                        color=["#2853B8", "#E07A2E"], capsize=3)
        n = sub.groupby("group")["n"].first()
        ax.legend([f"{g} (n={n[g]})" for g in labels.values()], frameon=False, loc="upper left")
        ax.set_ylim(0, 0.9); ax.set_ylabel("Test macro-F1"); ax.set_xlabel("")
    axes[0].set_title("By input length"); axes[1].set_title("By interview overlap with training data")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_breakdown.png"), dpi=200); plt.close(fig)

    # per-president on the validation split (the HF test split has no president / title metadata)
    pres = []
    vp = {"TF-IDF": tf_va["pred"].values, **{f"{best_mode}_s{best_seed}": best_va["pred_clarity"].values}}
    for name, p in vp.items():
        for who, d in va.groupby("president"):
            msk = va.index.isin(d.index)
            r = f1(va.loc[msk, "clarity_gold"], p[msk])
            pres.append({"model": name, "president": who, "n": int(msk.sum()),
                         "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})
    pd.DataFrame(pres).to_csv(os.path.join(OUT, "val_by_president.csv"), index=False)

    # label hierarchy: single vs dual, per-evasion-class F1, coarse-fine consistency
    hier = {}
    for m in [x for x in ["dual", "chunk"] if x in R]:
        ev_pc = {e: float(np.mean([x[1]["test"]["evasion"]["per_class"][e]["f1"] for x in R[m]])) for e in EVASION}
        sup = R[m][0][1]["test"]["evasion"]["per_class"]
        cons = [x[1]["test"]["consistency"] for x in R[m]]
        hier[m] = {"evasion_per_class_f1": ev_pc, "evasion_support": {e: sup[e]["support"] for e in EVASION},
                   "agree_rate": float(np.mean([c["agree_rate"] for c in cons])),
                   "acc_when_agree": float(np.mean([c["acc_when_agree"] for c in cons])),
                   "acc_when_disagree": float(np.mean([c["acc_when_disagree"] for c in cons
                                                       if c["acc_when_disagree"] is not None])),
                   "clarity_direct_f1": float(np.mean([x[1]["test"]["clarity"]["macro_f1"] for x in R[m]])),
                   "clarity_via_evasion_f1": float(np.mean([x[1]["test"]["clarity_via_evasion"]["macro_f1"]
                                                            for x in R[m]])),
                   "evasion_strict_f1": float(np.mean([x[1]["test"]["evasion"]["macro_f1"] for x in R[m]])),
                   "evasion_lenient_f1": float(np.mean([x[1]["test"]["evasion_lenient"]["macro_f1"] for x in R[m]])),
                   "clarity_lenient_f1": float(np.mean([x[1]["test"]["clarity_lenient"]["macro_f1"] for x in R[m]]))}
        # where do direct and taxonomy-mapped clarity disagree?
        dis = []
        for seed, _, p, _ in R[m]:
            mapped = p["pred_evasion"].map(EVASION_TO_CLARITY)
            d = p[mapped != p["pred_clarity"]]
            dis += [f"{a} -> via evasion {b}" for a, b in zip(d["pred_clarity"], mapped[d.index])]
        hier[m]["disagreement_patterns"] = pd.Series(dis).value_counts().head(8).to_dict()
    single_pc = {c: float(np.mean([x[1]["test"]["clarity"]["per_class"][c]["f1"] for x in R["single"]])) for c in CLARITY}
    dual_pc = {c: float(np.mean([x[1]["test"]["clarity"]["per_class"][c]["f1"] for x in R["dual"]])) for c in CLARITY}
    hier["single_vs_dual_clarity_per_class"] = {"single": single_pc, "dual": dual_pc}
    if EV:
        hier["evasion_only"] = {
            "evasion_per_class_f1": {e: float(np.mean([x[1]["test"]["evasion"]["per_class"][e]["f1"] for x in EV]))
                                     for e in EVASION},
            "evasion_strict_f1": [x[1]["test"]["evasion"]["macro_f1"] for x in EV],
            "evasion_lenient_f1": [x[1]["test"]["evasion_lenient"]["macro_f1"] for x in EV],
            "clarity_via_evasion_f1": [x[1]["test"]["clarity_via_evasion"]["macro_f1"] for x in EV],
            "val_evasion_f1": [x[1]["val"]["evasion"]["macro_f1"] for x in EV]}
        hier["dual_evasion_test_per_seed"] = [x[1]["test"]["evasion"]["macro_f1"] for x in R["dual"]]
        hier["dual_evasion_val_per_seed"] = [x[1]["val"]["evasion"]["macro_f1"] for x in R["dual"]]
    hier["single_vs_dual_val"] = {m: [x[1]["val"]["clarity"]["macro_f1"] for x in R[m]] for m in ["single", "dual"]}
    hier["single_vs_dual_test"] = {m: [x[1]["test"]["clarity"]["macro_f1"] for x in R[m]] for m in ["single", "dual"]}
    A["hierarchy"] = hier

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ev = pd.DataFrame({m: hier[m]["evasion_per_class_f1"] for m in ("evasion_only", "dual", "chunk") if m in hier}) \
        .reindex(EVASION)
    ev.index = [f"{e} (n={hier['dual']['evasion_support'][e]})" for e in EVASION]
    ev.rename(columns={"evasion_only": "evasion-only (3 seeds)", "dual": "dual-head (3 seeds)",
                       "chunk": "dual-head + chunking"}).plot(
        kind="barh", ax=ax, color=["#C9CED8", "#8FA8DC", "#2853B8"][-ev.shape[1]:], width=0.8)
    ax.invert_yaxis(); ax.set_xlabel("Test F1 (strict, majority-vote gold)"); ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="center right"); ax.set_title("Fine-grained evasion F1 per class")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_evasion_f1.png"), dpi=200); plt.close(fig)

    # error-case candidates from the selected model, with TF-IDF prediction for comparison
    e = te.copy()
    e["pred"] = best_te["pred_clarity"].values
    e["conf"] = best_te[[f"p_clarity_{c}" for c in CLARITY]].max(axis=1).values
    if "pred_evasion" in best_te:
        e["pred_evasion"] = best_te["pred_evasion"].values
    e["tfidf_pred"] = tf_te["pred"].values
    e = e[e["pred"] != e["clarity_gold"]].copy()
    e["answer_head"] = e["text_b"].str.slice(0, 400)
    e["answer_tail"] = e["text_b"].str.slice(-250)
    cols = ["uid", "clarity_gold", "pred", "conf", "evasion_gold", "ann_evasion", "pred_evasion", "tfidf_pred",
            "tok_len", "seen_interview", "text_a", "interview_question", "answer_head", "answer_tail"]
    e[[c for c in cols if c in e]].sort_values(["clarity_gold", "pred", "conf"], ascending=[True, True, False]) \
        .to_csv(os.path.join(OUT, "error_candidates.csv"), index=False)
    A["n_errors_best_model"] = int(len(e))
    A["error_pairs_best_model"] = (e["clarity_gold"] + " -> " + e["pred"]).value_counts().to_dict()

    # transfer breakdowns
    T = os.path.join(RESULTS, "transfer")
    if os.path.exists(os.path.join(T, "direct_roberta", "predictions_test.csv")):
        d = pd.read_csv(os.path.join(T, "direct_roberta", "predictions_test.csv"))
        A["transfer_direct_clarity_by_gold"] = pd.crosstab(d["gold"], d["pred_clarity"]).to_dict(orient="index")
        rt = pd.read_csv(os.path.join(T, "wgm_retrain_s42", "predictions_test.csv"))
        tt = pd.read_csv(os.path.join(T, "retrain_tfidf_predictions_test.csv"))
        dt = pd.read_csv(os.path.join(T, "direct_tfidf_predictions_test.csv"))
        adv = []
        for name, gold, pred, a in [("direct_tfidf", dt["gold"], dt["pred"], tt["adversarial"]),
                                    ("direct_roberta", d["gold"], d["pred"], d["adversarial"]),
                                    ("retrain_tfidf", tt["gold"], tt["pred"], tt["adversarial"]),
                                    ("retrain_roberta", rt["gold_refusal"], rt["pred_refusal"], rt["adversarial"])]:
            for v in [False, True]:
                msk = (a.astype(str).str.lower() == str(v).lower()).values
                r = f1(gold[msk], pred[msk], ["compliance", "refusal"])
                adv.append({"setting": name, "adversarial": v, "n": int(msk.sum()), "accuracy": r["accuracy"],
                            "macro_f1": r["macro_f1"], "refusal_recall": r["per_class"]["refusal"]["recall"],
                            "refusal_precision": r["per_class"]["refusal"]["precision"]})
        pd.DataFrame(adv).to_csv(os.path.join(OUT, "transfer_by_adversarial.csv"), index=False)
        m = load_json(os.path.join(T, "metrics_transfer_tfidf.json"))
        A["transfer_tfidf_top_features"] = m["retrain_tfidf"].get("top_features")
        A["transfer_direct_tfidf_clarity_dist"] = m["direct_tfidf"].get("pred_clarity_dist")

    A["tfidf_top_features"] = tf[best_tf].get("top_features")
    save_json(A, os.path.join(OUT, "analysis.json"))
    log("analysis written: " + ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
