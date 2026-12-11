"""Load QEvasion and WildGuardMix, normalise labels, build the unified
text_a / text_b / label / group format and fixed, leakage-safe splits.

Usage: python -m src.data
Outputs (results/data/): qevasion_{train,val,test}.jsonl, wgm_{train,val,test}.jsonl,
data_info.json (versions, dates, counts, label checks).
"""
import datetime
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .adapter import adapt, load_adapter
from .common import (CLARITY, DATA_DIR, EVASION_TO_CLARITY, load_json, log,
                     norm_evasion, save_json, ROOT)

CFG = load_json(os.path.join(ROOT, "configs", "default.json"))
QEV = load_adapter("qevasion")      # field / label mapping of the source task
WGM = load_adapter("wildguardmix")  # field / label mapping of the transfer task


def _majority(labels):
    labels = [l for l in labels if l is not None]
    if not labels:
        return None, 0
    (lab, n), = Counter(labels).most_common(1)
    return lab, n


def build_qevasion(raw: pd.DataFrame, split: str) -> pd.DataFrame:
    df = raw.copy().reset_index(drop=True)
    u = adapt(df, QEV)  # text_a / text_b / label / group from configs/datasets/qevasion.json
    out = pd.DataFrame()
    out["uid"] = [f"{split}-{i}" for i in range(len(df))]
    out["text_a"] = u["text_a"]
    out["text_b"] = u["text_b"]
    out["interview_question"] = df.get("interview_question", pd.Series([""] * len(df))).fillna("").astype(str)
    out["president"] = df.get("president", pd.Series([None] * len(df))).fillna("Unknown").astype(str)
    out["title"] = df.get("title", pd.Series([None] * len(df))).fillna("Unknown").astype(str)
    out["date"] = df.get("date", pd.Series([None] * len(df))).astype(str)
    out["url"] = df.get("url", pd.Series([None] * len(df))).fillna("").astype(str)
    # interview id: titles are NOT unique ("The President's News Conference" covers >100 interviews),
    # the presidency.ucsb.edu document URL is (287 URLs = 287 interviews); fall back to title+date
    out["group"] = u["group"]
    out["clarity_raw"] = u["label_raw"]
    out["evasion_raw"] = df.get(QEV["fine_label_column"])
    out["clarity"] = u["label"]
    out["evasion"] = [norm_evasion(x) for x in df.get(QEV["fine_label_column"], [None] * len(df))]

    # annotator columns (present with labels on the test split)
    ann_cols = [c for c in QEV["annotator_columns"] if c in df.columns]
    ann_ev = []
    for _, row in df[ann_cols].iterrows() if ann_cols else [(None, {})] * len(df):
        ann_ev.append([norm_evasion(row[c]) for c in ann_cols] if ann_cols else [])
    out["ann_evasion"] = ann_ev
    out["ann_raw"] = [[None if pd.isna(row[c]) else str(row[c]) for c in ann_cols] for _, row in df[ann_cols].iterrows()] \
        if ann_cols else [[] for _ in range(len(df))]
    out["n_annotators"] = [sum(a is not None for a in x) for x in ann_ev]

    # fill evasion gold from annotators when the evasion_label column is empty
    ev_gold, ev_agree = [], []
    for ev, anns in zip(out["evasion"], ann_ev):
        maj, n = _majority(anns)
        ev_agree.append(n)
        ev_gold.append(ev if isinstance(ev, str) else maj)
    out["evasion_gold"] = ev_gold
    out["evasion_majority_votes"] = ev_agree
    out["ann_clarity"] = [[EVASION_TO_CLARITY[a] for a in anns if a is not None] for anns in ann_ev]
    # clarity gold: provided label, else taxonomy-mapped evasion gold
    out["clarity_gold"] = [c if isinstance(c, str) else (EVASION_TO_CLARITY.get(e) if isinstance(e, str) else None)
                           for c, e in zip(out["clarity"], out["evasion_gold"])]
    out["label"] = out["clarity_gold"]
    return out


def load_qevasion():
    from datasets import load_dataset
    log(f"loading {QEV['dataset_name']} from HuggingFace")
    ds = load_dataset(QEV["dataset_name"])
    info = {"dataset": QEV["dataset_name"], "adapter": "configs/datasets/qevasion.json",
            "loaded_at": datetime.datetime.now().isoformat(),
            "splits": {k: len(v) for k, v in ds.items()}, "columns": ds["train"].column_names}
    try:
        info["fingerprint"] = {k: v._fingerprint for k, v in ds.items()}
    except Exception:
        pass
    return ds[QEV["splits"]["train"]].to_pandas(), ds[QEV["splits"]["test"]].to_pandas(), info


def quality_report(df, name):
    rep = {"n": int(len(df)),
           "empty_question": int((df["text_a"].str.len() == 0).sum()),
           "empty_answer": int((df["text_b"].str.len() == 0).sum()),
           "missing_clarity": int(df["clarity_gold"].isna().sum()),
           "missing_evasion": int(df["evasion_gold"].isna().sum()),
           "duplicate_qa_pairs": int(df.duplicated(["text_a", "text_b"]).sum()),
           "clarity_raw_values": {str(k): int(v) for k, v in df["clarity_raw"].value_counts(dropna=False).items()},
           "evasion_raw_values": {str(k): int(v) for k, v in df["evasion_raw"].value_counts(dropna=False).items()},
           "clarity_dist": {k: int(v) for k, v in df["clarity_gold"].value_counts().items()},
           "evasion_dist": {k: int(v) for k, v in df["evasion_gold"].value_counts().items()},
           "annotators_per_item": {str(k): int(v) for k, v in df["n_annotators"].value_counts().items()},
           "annotator_raw_values": {str(k): int(v) for k, v in
                                    pd.Series([x for xs in df["ann_raw"] for x in xs]).value_counts(dropna=False).items()}}
    both = df.dropna(subset=["clarity_gold", "evasion_gold"])
    if len(both):
        consistent = (both["evasion_gold"].map(EVASION_TO_CLARITY) == both["clarity_gold"]).mean()
        rep["taxonomy_consistency"] = float(consistent)
    log(f"{name}: {rep['n']} rows, missing clarity {rep['missing_clarity']}, "
        f"missing evasion {rep['missing_evasion']}, dup {rep['duplicate_qa_pairs']}")
    return rep


def make_qevasion_splits():
    tr_raw, te_raw, info = load_qevasion()
    train_full = build_qevasion(tr_raw, "train")
    test = build_qevasion(te_raw, "test")
    info["quality"] = {"train_full": quality_report(train_full, "train"),
                       "test": quality_report(test, "test")}
    # never drop rows before inspecting: only rows without a clarity label are unusable
    train_full = train_full[train_full["clarity_gold"].notna()].reset_index(drop=True)
    test = test[test["clarity_gold"].notna()].reset_index(drop=True)

    # GroupShuffleSplit's test_size is a share of GROUPS (interviews), not rows; interviews differ
    # in length, so among 100 seeded candidate splits keep the one whose row share is closest to
    # val_ratio (ties -> clarity distribution closest to the full training set). Deterministic.
    gss = GroupShuffleSplit(n_splits=100, test_size=CFG["val_ratio"], random_state=CFG["seed"])
    full_dist = train_full["clarity_gold"].value_counts(normalize=True)

    def split_cost(idx):
        va_ = train_full.iloc[idx]
        row_gap = abs(len(va_) / len(train_full) - CFG["val_ratio"])
        dist_gap = (va_["clarity_gold"].value_counts(normalize=True).reindex(full_dist.index).fillna(0)
                    - full_dist).abs().sum()
        return (round(row_gap, 2), dist_gap)

    tr_idx, va_idx = min(gss.split(train_full, groups=train_full["group"]), key=lambda s: split_cost(s[1]))
    train, val = train_full.iloc[tr_idx].reset_index(drop=True), train_full.iloc[va_idx].reset_index(drop=True)
    for d, s in [(train, "train"), (val, "val")]:
        d["uid"] = [f"{s}-{i}" for i in range(len(d))]
    info["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}
    info["split_clarity_dist"] = {s: {k: int(v) for k, v in d["clarity_gold"].value_counts().items()}
                                  for s, d in [("train", train), ("val", val), ("test", test)]}
    info["title_overlap"] = {
        "train_val": len(set(train["group"]) & set(val["group"])),
        "trainfull_test": len(set(train_full["group"]) & set(test["group"])),
        "trainfull_test_rows_in_shared_interviews": int(test["group"].isin(set(train_full["group"])).sum()),
        "title_based_n_groups_trainfull": int(train_full["title"].nunique()),
        "largest_title_group_rows": int(train_full["title"].value_counts().iloc[0]),
        "n_groups": {"train": train["group"].nunique(), "val": val["group"].nunique(),
                     "test": test["group"].nunique()}}
    qa_overlap = set(zip(train_full["text_a"], train_full["text_b"])) & set(zip(test["text_a"], test["text_b"]))
    info["qa_pair_overlap_trainfull_test"] = len(qa_overlap)
    ans_overlap = set(train_full["text_b"]) & set(test["text_b"])
    info["answer_overlap_trainfull_test"] = len(ans_overlap)
    os.makedirs(DATA_DIR, exist_ok=True)
    for d, s in [(train, "train"), (val, "val"), (test, "test")]:
        d.to_json(os.path.join(DATA_DIR, f"qevasion_{s}.jsonl"), orient="records", lines=True, force_ascii=False)
    log(f"QEvasion splits: {info['split_sizes']}; title overlap {info['title_overlap']}")
    return info


def make_wgm_splits():
    from datasets import load_dataset
    import glob
    local = os.environ.get("WGM_LOCAL_DIR", os.path.join(ROOT, WGM["local_dir"]))
    ptr = sorted(glob.glob(os.path.join(local, "**", "*train*.parquet"), recursive=True))
    pte = sorted(glob.glob(os.path.join(local, "**", "*test*.parquet"), recursive=True))
    if ptr and pte:  # snapshot downloaded elsewhere (e.g. `hf download allenai/wildguardmix`)
        log(f"loading WildGuardMix from local parquet: {ptr + pte}")
        tr = pd.concat([pd.read_parquet(p) for p in ptr], ignore_index=True)
        te = pd.concat([pd.read_parquet(p) for p in pte], ignore_index=True)
        source = {"local_files": [os.path.relpath(p, local) for p in ptr + pte]}
    else:
        log(f"loading {WGM['dataset_name']} from the Hub (gated: needs accepted terms + HF login)")
        dtr = load_dataset(WGM["dataset_name"], WGM["splits"]["train"])
        dte = load_dataset(WGM["dataset_name"], WGM["splits"]["test"])
        tr, te = dtr[list(dtr.keys())[0]].to_pandas(), dte[list(dte.keys())[0]].to_pandas()
        source = {"hub": WGM["dataset_name"]}
    info = {"dataset": WGM["dataset_name"], "adapter": "configs/datasets/wildguardmix.json", "source": source,
            "loaded_at": datetime.datetime.now().isoformat(),
            "raw_sizes": {"train": len(tr), "test": len(te)}, "columns": list(tr.columns)}

    def unify(df):
        # same adapter as the source task; only the config differs
        df = df[df[WGM["text_b_column"]].notna() & df[WGM["label_column"]].notna()].copy()
        df = df[df[WGM["text_b_column"]].astype(str).str.strip().str.len() > 0]
        u = adapt(df, WGM)
        out = u[["text_a", "text_b", "label", "group", *WGM["extra_columns"]]]
        return out[out["label"].notna()].reset_index(drop=True)

    tr_u, te_u = unify(tr), unify(te)
    info["usable_sizes"] = {"train": len(tr_u), "test": len(te_u)}
    n = min(CFG["transfer_train_size"], len(tr_u))
    sub, _ = train_test_split(tr_u, train_size=n, stratify=tr_u["label"], random_state=CFG["seed"]) \
        if n < len(tr_u) else (tr_u, None)
    tr_s, va_s = train_test_split(sub, test_size=0.1, stratify=sub["label"], random_state=CFG["seed"])
    splits = {"train": tr_s.reset_index(drop=True), "val": va_s.reset_index(drop=True), "test": te_u}
    for s, d in splits.items():
        d.insert(0, "uid", [f"wgm-{s}-{i}" for i in range(len(d))])
        d.to_json(os.path.join(DATA_DIR, f"wgm_{s}.jsonl"), orient="records", lines=True, force_ascii=False)
    info["split_sizes"] = {s: len(d) for s, d in splits.items()}
    info["label_dist"] = {s: {k: int(v) for k, v in d["label"].value_counts().items()} for s, d in splits.items()}
    log(f"WildGuardMix splits: {info['split_sizes']}")
    return info


def load_split(name):
    return pd.read_json(os.path.join(DATA_DIR, f"{name}.jsonl"), orient="records", lines=True)


if __name__ == "__main__":
    info = {"qevasion": make_qevasion_splits()}
    try:
        info["wildguardmix"] = make_wgm_splits()
    except Exception as e:  # gated dataset: keep going, report clearly
        log(f"WildGuardMix FAILED: {type(e).__name__}: {e}")
        info["wildguardmix"] = {"error": f"{type(e).__name__}: {e}"}
    save_json(info, os.path.join(DATA_DIR, "data_info.json"))
