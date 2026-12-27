"""Config-driven field adapter.

A dataset config (configs/datasets/<name>.json) only decides which raw columns become
text_a / text_b / label / group and how raw label strings are mapped; tokenisation, models,
training, evaluation and analysis code are shared by every dataset.
"""
import os

import pandas as pd

from .common import ROOT, load_json


def load_adapter(name):
    return load_json(os.path.join(ROOT, "configs", "datasets", f"{name}.json"))


def _col(df, name, default=None):
    return df[name] if name and name in df.columns else pd.Series([default] * len(df), index=df.index)


def map_label(x, mapping):
    """Raw label -> canonical label via the config's label_mapping (case/space-insensitive); None if unmapped."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    lm = {str(k).strip().lower(): v for k, v in mapping.items()}
    return lm.get(str(x).strip().lower())


def adapt(df, cfg):
    """Unified frame with text_a, text_b, label_raw, label, group (+ extra columns)."""
    out = pd.DataFrame(index=df.index)
    out["text_a"] = _col(df, cfg["text_a_column"], "").fillna("").astype(str).str.strip()
    out["text_b"] = _col(df, cfg["text_b_column"], "").fillna("").astype(str).str.strip()
    out["label_raw"] = _col(df, cfg["label_column"])
    out["label"] = [map_label(x, cfg["label_mapping"]) for x in out["label_raw"]]
    grp = _col(df, cfg.get("group_column")).fillna("").astype(str)
    fb = cfg.get("group_fallback_columns")
    if fb:  # e.g. QEvasion: interview URL, else "title|date"
        alt = ["|".join(str(v) for v in vals) for vals in zip(*[_col(df, c, "Unknown").fillna("Unknown") for c in fb])]
        grp = pd.Series([g if g else a for g, a in zip(grp, alt)], index=df.index)
    else:
        grp = grp.replace("", cfg.get("group_missing", "na"))
    out["group"] = grp
    for new, src in cfg.get("extra_columns", {}).items():
        out[new] = _col(df, src)
    return out
