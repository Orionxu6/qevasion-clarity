"""Majority baseline and TF-IDF + Logistic Regression (baseline A).

Compares unigram vs unigram+bigram and class_weight None vs balanced;
C is chosen on the validation split. Usage: python -m src.tfidf
"""
import itertools
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .common import (C2I, CLARITY, RESULTS, ROOT, lenient_metrics, load_json, log, metrics,
                     save_json, set_seed)
from .data import load_split

CFG = load_json(os.path.join(ROOT, "configs", "default.json"))
SEP = " [SEP] "


def joined(df):
    return (df["text_a"].fillna("") + SEP + df["text_b"].fillna("")).tolist()


def save_preds(df, y_pred, proba, labels, path, extra=None):
    out = pd.DataFrame({"uid": df["uid"], "gold": [labels[i] for i in df["_y"]],
                        "pred": [labels[i] for i in y_pred]})
    for j, lab in enumerate(labels):
        out[f"p_{lab}"] = proba[:, j]
    if extra is not None:
        for k, v in extra.items():
            out[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)


def make_pipe(ngram, cw, C, seed):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=tuple(ngram), lowercase=True, min_df=CFG["tfidf"]["min_df"],
                                  max_features=CFG["tfidf"]["max_features"], sublinear_tf=True,
                                  strip_accents="unicode")),
        ("lr", LogisticRegression(C=C, class_weight=cw, max_iter=3000, random_state=seed)),
    ])


def lenient_for(df, y_pred):
    sets = [list(s) + [g] for s, g in zip(df["ann_clarity"], df["clarity_gold"])]
    return lenient_metrics(sets, [CLARITY[i] for i in y_pred], CLARITY) if "ann_clarity" in df else None


def main():
    set_seed(CFG["seed"])
    out_dir = os.path.join(RESULTS, "qevasion")
    tr, va, te = load_split("qevasion_train"), load_split("qevasion_val"), load_split("qevasion_test")
    for d in (tr, va, te):
        d["_y"] = d["clarity_gold"].map(C2I)
    results = {}

    # majority-class baseline
    maj = int(tr["_y"].value_counts().idxmax())
    for name, d in [("val", va), ("test", te)]:
        yp = np.full(len(d), maj)
        results.setdefault("majority", {})[name] = metrics(d["_y"], yp, CLARITY)
    yp = np.full(len(te), maj)
    save_preds(te, yp, np.eye(3)[yp], CLARITY, os.path.join(out_dir, "majority", "predictions_test.csv"))
    yv = np.full(len(va), maj)
    save_preds(va,yv,np.eye(3)[yv],CLARITY,os.path.join(out_dir,"majority","predictions_val.csv"))
    results["majority"]["test_lenient"] = lenient_for(te, yp)
    log(f"majority: test macro-F1 {results['majority']['test']['macro_f1']:.4f}")

    grid = []
    for ngram, cw in itertools.product(CFG["tfidf"]["ngram_ranges"], CFG["tfidf"]["class_weights"]):
        best = None
        for C in CFG["tfidf"]["C_grid"]:
            t0 = time.time()
            pipe = make_pipe(ngram, cw, C, CFG["seed"]).fit(joined(tr), tr["_y"])
            f1 = metrics(va["_y"], pipe.predict(joined(va)), CLARITY)["macro_f1"]
            grid.append({"ngram": f"{ngram[0]}-{ngram[1]}", "class_weight": str(cw), "C": C,
                         "val_macro_f1": f1, "secs": round(time.time() - t0, 1)})
            if best is None or f1 > best[0]:
                best = (f1, C, pipe)
        f1, C, pipe = best
        name = f"tfidf_ng{ngram[0]}{ngram[1]}_{'bal' if cw else 'none'}"
        r = {"config": {"ngram_range": ngram, "class_weight": cw, "C": C,
                        "min_df": CFG["tfidf"]["min_df"], "max_features": CFG["tfidf"]["max_features"],
                        "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_)}}
        for split, d in [("val", va), ("test", te)]:
            yp = pipe.predict(joined(d))
            r[split] = metrics(d["_y"], yp, CLARITY)
            if split == "test":
                proba = pipe.predict_proba(joined(d))
                save_preds(d, yp, proba, CLARITY, os.path.join(out_dir, name, "predictions_test.csv"))
                r["test_lenient"] = lenient_for(d, yp)
        save_preds(va, pipe.predict(joined(va)), pipe.predict_proba(joined(va)), CLARITY,
                   os.path.join(out_dir, name, "predictions_val.csv"))
        results[name] = r
        log(f"{name}: C={C} val F1 {r['val']['macro_f1']:.4f} test F1 {r['test']['macro_f1']:.4f}")
        with open(os.path.join(out_dir, name, "model.pkl"), "wb") as f:
            pickle.dump(pipe, f)

        # most indicative n-grams per class (for the analysis of surface cues)
        vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
        coef = pipe.named_steps["lr"].coef_
        r["top_features"] = {CLARITY[k]: vocab[np.argsort(coef[k])[::-1][:25]].tolist() for k in range(3)}

    pd.DataFrame(grid).to_csv(os.path.join(out_dir, "tfidf_grid.csv"), index=False)
    tf_names = [k for k in results if k.startswith("tfidf")]
    best_name = max(tf_names, key=lambda k: results[k]["val"]["macro_f1"])
    results["best_tfidf"] = best_name
    save_json(results, os.path.join(out_dir, "metrics_tfidf.json"))
    log(f"best TF-IDF on val: {best_name}")


if __name__ == "__main__":
    main()
