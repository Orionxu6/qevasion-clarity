"""Raw field profile of QEvasion (field types, missing ratios, raw label strings and their
mapping) plus Table-1 statistics on the official splits. Prints a human-readable summary
(used as the data-loading screenshot in the report) and saves it as JSON.

Usage: python -m src.profile_fields
Output: results/analysis/field_profile.json
"""
import os

import numpy as np
import pandas as pd

from .adapter import load_adapter, map_label
from .common import RESULTS, save_json


def missing_ratio(s):
    blank = s.isna() | s.astype(str).str.strip().isin(["", "None", "nan"])
    return float(blank.mean())


def main():
    from datasets import load_dataset
    cfg = load_adapter("qevasion")
    ds = load_dataset(cfg["dataset_name"],revision=cfg["revision"])
    out = {"dataset": cfg["dataset_name"], "fingerprint": {k: v._fingerprint for k, v in ds.items()}, "splits": {}}
    print(f"$ python -m src.profile_fields      # {cfg['dataset_name']}")
    for split in ("train", "test"):
        df = ds[split].to_pandas()
        feats = ds[split].features
        prof = {c: {"type": str(getattr(feats[c], "dtype", type(feats[c]).__name__)),
                    "missing_ratio": missing_ratio(df[c])} for c in df.columns}
        qw = df[cfg["text_a_column"]].fillna("").str.split().str.len()
        aw = df[cfg["text_b_column"]].fillna("").str.split().str.len()
        raw = df[cfg["label_column"]].value_counts(dropna=False).to_dict()
        out["splits"][split] = {
            "n": len(df), "fields": prof,
            "missing_core": int((df[[cfg["text_a_column"], cfg["text_b_column"], cfg["label_column"]]]
                                 .apply(lambda s: s.isna() | (s.astype(str).str.strip() == "")).any(axis=1)).sum()),
            "q_words_mean": float(qw.mean()), "a_words_mean": float(aw.mean()), "a_words_median": float(np.median(aw)),
            "clarity_raw": {str(k): int(v) for k, v in raw.items()},
            "clarity_mapped": {str(k): map_label(k, cfg["label_mapping"]) for k in raw}}
        s = out["splits"][split]
        print(f"[{split}] rows={s['n']}  core-field rows missing={s['missing_core']}  "
              f"avg words: question {s['q_words_mean']:.2f}, answer {s['a_words_mean']:.2f} (median {s['a_words_median']:.0f})")
        print("  field                type      missing")
        for c, v in prof.items():
            print(f"  {c:<20} {v['type']:<9} {v['missing_ratio']:6.1%}")
        print("  clarity_label raw -> mapped: " + ", ".join(f"{k} ({n}) -> {s['clarity_mapped'][k]}"
                                                       for k, n in s["clarity_raw"].items()))
    save_json(out, os.path.join(RESULTS, "analysis", "field_profile.json"))


if __name__ == "__main__":
    main()
