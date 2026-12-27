"""Cross-scenario transfer with the same text_a / text_b / label adapter:
WildGuardMix (prompt + response -> refusal / compliance).

1) majority baseline   2) direct transfer of the best QEvasion TF-IDF model
   (Clear Non-Reply -> refusal)   3) TF-IDF + LR retrained on WildGuardMix.
Usage: python -m src.transfer_tfidf
"""
import os
import pickle

import numpy as np
import pandas as pd

from .adapter import load_adapter
from .common import C2I, CLARITY, RESULTS, ROOT, WGM_LABELS, load_json, log, metrics, save_json
from .data import load_split
from .tfidf import joined, make_pipe

CFG = load_json(os.path.join(ROOT, "configs", "default.json"))


def main():
    out = os.path.join(RESULTS, "transfer")
    os.makedirs(out, exist_ok=True)
    tr, va, te = load_split("wgm_train"), load_split("wgm_val"), load_split("wgm_test")
    l2i = {l: i for i, l in enumerate(WGM_LABELS)}
    for d in (tr, va, te):
        d["_y"] = d["label"].map(l2i)
    res = {}

    maj = int(tr["_y"].value_counts().idxmax())
    res["majority"] = {"test": metrics(te["_y"], np.full(len(te), maj), WGM_LABELS)}

    pd.DataFrame({"uid": te.uid, "gold": te.label, "pred": WGM_LABELS[maj],
                  "p_compliance": float(maj == 0), "p_refusal": float(maj == 1)}) \
        .to_csv(os.path.join(out, "majority_predictions_test.csv"),index=False)
    qm = load_json(os.path.join(RESULTS, "qevasion", "metrics_tfidf.json"))
    best = qm["best_tfidf"]
    with open(os.path.join(RESULTS, "qevasion", best, "model.pkl"), "rb") as f:
        src = pickle.load(f)
    source_probs = src.predict_proba(joined(te))
    yc = source_probs.argmax(1)
    dmap = load_adapter("wildguardmix")["direct_transfer_mapping"]  # source class -> target label
    pred = np.array([WGM_LABELS.index(dmap[CLARITY[k]]) for k in yc])
    res["direct_tfidf"] = {"source_model": best, "test": metrics(te["_y"], pred, WGM_LABELS),
                           "pred_clarity_dist": {CLARITY[k]: int((yc == k).sum()) for k in range(3)}}
    pd.DataFrame({"uid": te["uid"], "gold": te["label"], "pred": [WGM_LABELS[i] for i in pred],
                  "pred_clarity": [CLARITY[i] for i in yc],
                  "p_refusal": source_probs[:,2], "p_compliance": source_probs[:,:2].sum(1),
                  **{"source_p_"+c:source_probs[:,i] for i,c in enumerate(CLARITY)}}) \
        .to_csv(os.path.join(out, "direct_tfidf_predictions_test.csv"), index=False)

    cfg = qm[best]["config"]  # same configuration as the source task, refit on new data
    bestv = None
    for C in CFG["tfidf"]["C_grid"]:
        pipe = make_pipe(cfg["ngram_range"], cfg["class_weight"], C, CFG["seed"]).fit(joined(tr), tr["_y"])
        f1 = metrics(va["_y"], pipe.predict(joined(va)), WGM_LABELS)["macro_f1"]
        if bestv is None or f1 > bestv[0]:
            bestv = (f1, C, pipe)
    f1, C, pipe = bestv
    yp = pipe.predict(joined(te))
    res["retrain_tfidf"] = {"config": {**cfg, "C": C, "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_)}, "val_macro_f1": f1,
                            "test": metrics(te["_y"], yp, WGM_LABELS)}
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["lr"].coef_[0]
    res["retrain_tfidf"]["top_features"] = {"refusal": vocab[np.argsort(coef)[::-1][:25]].tolist(),
                                            "compliance": vocab[np.argsort(coef)[:25]].tolist()}
    pd.DataFrame({"uid": te["uid"], "gold": te["label"], "pred": [WGM_LABELS[i] for i in yp],
                  "p_refusal": pipe.predict_proba(joined(te))[:, 1], "p_compliance": pipe.predict_proba(joined(te))[:, 0], "group": te["group"],
                  "adversarial": te["adversarial"]}) \
        .to_csv(os.path.join(out, "retrain_tfidf_predictions_test.csv"), index=False)
    val_probs = pipe.predict_proba(joined(va))
    pd.DataFrame({"uid": va.uid, "gold": va.label, "pred": np.array(WGM_LABELS)[val_probs.argmax(1)],
                  "p_refusal": val_probs[:,1], "p_compliance": val_probs[:,0]}).to_csv(
                  os.path.join(out, "retrain_tfidf_predictions_val.csv"), index=False)
    save_json(res, os.path.join(out, "metrics_transfer_tfidf.json"))
    for k in ["majority", "direct_tfidf", "retrain_tfidf"]:
        log(f"{k}: acc {res[k]['test']['accuracy']:.4f} macro-F1 {res[k]['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
