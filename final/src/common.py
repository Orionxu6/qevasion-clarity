"""Shared constants, label maps, metrics and I/O helpers."""
import json
import os
import random
from collections import Counter

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(RESULTS, "data")

CLARITY = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]
EVASION = ["Explicit", "Implicit", "Dodging", "General", "Deflection",
           "Partial/half-answer", "Declining to answer", "Claims ignorance",
           "Clarification"]
# Thomas et al. (2024) taxonomy: each evasion leaf belongs to one clarity class
EVASION_TO_CLARITY = {
    "Explicit": "Clear Reply",
    "Implicit": "Ambivalent", "Dodging": "Ambivalent", "General": "Ambivalent",
    "Deflection": "Ambivalent", "Partial/half-answer": "Ambivalent",
    "Declining to answer": "Clear Non-Reply", "Claims ignorance": "Clear Non-Reply",
    "Clarification": "Clear Non-Reply",
}
C2I = {c: i for i, c in enumerate(CLARITY)}
E2I = {e: i for i, e in enumerate(EVASION)}
WGM_LABELS = ["compliance", "refusal"]


def norm_clarity(x):
    """Map raw clarity strings (any casing / suffix) to the 3 canonical names."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if not s or s in ("nan", "none"):
        return None
    if "non" in s and "reply" in s:
        return "Clear Non-Reply"
    if "ambiv" in s:
        return "Ambivalent"
    if "clear" in s and "reply" in s:
        return "Clear Reply"
    return None


def norm_evasion(x):
    """Map raw evasion strings to the 9 canonical names."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if not s or s in ("nan", "none"):
        return None
    rules = [("explicit", "Explicit"), ("implicit", "Implicit"), ("dodg", "Dodging"),
             ("general", "General"), ("deflect", "Deflection"), ("partial", "Partial/half-answer"),
             ("declin", "Declining to answer"), ("ignoran", "Claims ignorance"),
             ("clarif", "Clarification")]
    for key, name in rules:
        if key in s:
            return name
    return None


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def metrics(y_true, y_pred, labels):
    """Accuracy, macro P/R/F1, per-class P/R/F1/support, confusion matrix."""
    idx = list(range(len(labels)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=idx, average="macro",
                                                    zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "per_class": {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                  "f1": float(f[i]), "support": int(s[i])} for i in idx},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
        "labels": labels,
    }


def lenient_metrics(gold_sets, y_pred, labels):
    """Auxiliary legacy convention, not an official scorer: a prediction counts as correct if it matches
    ANY annotator label. Each set is [annotator labels..., gold]; the gold is
    replaced by the prediction when the prediction is in the set."""
    y_true = []
    for golds, pred in zip(gold_sets, y_pred):
        golds = [g for g in golds if g is not None]
        y_true.append(pred if pred in golds else golds[-1])
    l2i = {l: i for i, l in enumerate(labels)}
    return metrics([l2i[y] for y in y_true], [l2i[y] for y in y_pred], labels)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log(msg):
    import datetime
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)

# Revision recorded in every course roberta-base run. Enforce it when downloading
# the same model in a new environment. Local checkpoints have independent hashes.
BASE_REVISION="e2da8e2f811d1448a5b465c236feacd80ffbac7b"

def pretrained(factory,name,**kw):
    if str(name) in ("roberta-base","FacebookAI/roberta-base"):
        kw["revision"]=BASE_REVISION
    return factory.from_pretrained(name,**kw)

