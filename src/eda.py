"""Exploratory data analysis: Table 1 statistics, label / length / source plots.

Usage: python -m src.eda   (after python -m src.data)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .common import CLARITY, EVASION, RESULTS, log, save_json
from .data import load_split

FIG = os.path.join(RESULTS, "figures")
sns.set_theme(style="whitegrid", font_scale=1.0)
PAL = {"Clear Reply": "#2853B8", "Ambivalent": "#8FA8DC", "Clear Non-Reply": "#E07A2E"}


def words(s):
    return s.fillna("").astype(str).str.split().str.len()


def table1(splits):
    rows = []
    for name, df in splits.items():
        if df is None:
            continue
        miss = int((df["text_a"].str.len() == 0).sum() + (df["text_b"].str.len() == 0).sum()
                   + df["label"].isna().sum())
        rows.append({"split": name, "n": len(df), "missing": miss,
                     "q_len_words": round(float(words(df["text_a"]).mean()), 1),
                     "a_len_words": round(float(words(df["text_b"]).mean()), 1),
                     "a_len_median": float(words(df["text_b"]).median())})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RESULTS, "tables", "table1_data_stats.csv"), index=False)
    return t


def token_lengths(df):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("roberta-base")
    except Exception as e:
        log(f"tokenizer unavailable ({e}); skip token lengths")
        return None
    lens = [len(tok(q, a, truncation=False)["input_ids"]) for q, a in zip(df["text_a"], df["text_b"])]
    return np.array(lens)


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
    tr, va, te = load_split("qevasion_train"), load_split("qevasion_val"), load_split("qevasion_test")
    full = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")], ignore_index=True)
    wgm = {}
    for s in ["train", "test"]:
        p = os.path.join(RESULTS, "data", f"wgm_{s}.jsonl")
        wgm[s] = load_split(f"wgm_{s}") if os.path.exists(p) else None
    t1 = table1({"QEvasion-train": tr, "QEvasion-val": va, "QEvasion-test": te,
                 "WildGuardMix-train": wgm["train"], "WildGuardMix-test": wgm["test"]})
    log("\n" + t1.to_string(index=False))
    stats = {"table1": t1.to_dict(orient="records")}

    # Fig: clarity distribution by split
    fig, ax = plt.subplots(figsize=(7, 4))
    cnt = full.groupby(["split", "clarity_gold"]).size().unstack(fill_value=0)[CLARITY]
    pct = cnt.div(cnt.sum(1), axis=0) * 100
    pct.loc[["train", "val", "test"]].plot(kind="bar", ax=ax, color=[PAL[c] for c in CLARITY], rot=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f%%", fontsize=8)
    ax.set_ylim(0, 80); ax.legend(title="", loc="upper left", ncol=3, frameon=False)
    ax.set_ylabel("Share of samples (%)"); ax.set_xlabel(""); ax.set_title("Clarity label distribution")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_clarity_dist.png"), dpi=200); plt.close(fig)
    stats["clarity_counts"] = cnt.to_dict(orient="index")

    # Fig: evasion distribution (train+val, gold)
    ev = pd.concat([tr, va])["evasion_gold"].value_counts().reindex(EVASION).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    from .common import EVASION_TO_CLARITY
    ax.barh(ev.index[::-1], ev.values[::-1], color=[PAL[EVASION_TO_CLARITY[e]] for e in ev.index[::-1]])
    for i, v in enumerate(ev.values[::-1]):
        ax.text(v + 5, i, f"{int(v)}", va="center", fontsize=8)
    ax.set_xlabel("Count (train + val)"); ax.set_title("Evasion label distribution (colour = clarity parent)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_evasion_dist.png"), dpi=200); plt.close(fig)
    stats["evasion_counts"] = {k: int(v) for k, v in ev.items()}

    # Fig: length distributions by clarity
    full["q_words"], full["a_words"] = words(full["text_a"]), words(full["text_b"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title in [(axes[0], "q_words", "Question length (words)"),
                           (axes[1], "a_words", "Answer length (words)")]:
        sns.boxplot(data=full[full.split != "test"], x="clarity_gold", y=col, order=CLARITY,
                    palette=PAL, ax=ax, showfliers=False, hue="clarity_gold", legend=False)
        ax.set_xlabel(""); ax.set_ylabel(""); ax.set_title(title)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_length_by_clarity.png"), dpi=200); plt.close(fig)
    stats["length_by_clarity"] = full[full.split != "test"].groupby("clarity_gold")[["q_words", "a_words"]] \
        .median().to_dict(orient="index")

    # token lengths (share above 512)
    tl = token_lengths(pd.concat([tr, va]))
    if tl is not None:
        stats["token_len"] = {"mean": float(tl.mean()), "median": float(np.median(tl)),
                              "p95": float(np.percentile(tl, 95)), "max": int(tl.max()),
                              "share_gt_512": float((tl > 512).mean()),
                              "share_gt_2048": float((tl > 2048).mean())}
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(np.clip(tl, 0, 2500), bins=50, color="#2853B8")
        ax.axvline(512, color="#E07A2E", ls="--", lw=2, label="512-token limit")
        ax.set_xlabel("RoBERTa tokens (question + answer)"); ax.set_ylabel("Samples")
        ax.set_title(f"{stats['token_len']['share_gt_512']*100:.1f}% of train+val exceed 512 tokens")
        ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_token_length.png"), dpi=200)
        plt.close(fig)

    # source / leakage: samples per president and per interview
    pres = full.groupby(["split", "president"]).size().unstack(fill_value=0)
    stats["president_counts"] = pres.to_dict(orient="index")
    fig, ax = plt.subplots(figsize=(7, 4))
    pt = pres.T[["train", "val", "test"]]
    pt.index = [i.replace("Joseph R. ", "").replace("Donald J. ", "").replace("George W. ", "").replace("Barack ", "")
                for i in pt.index]
    pt.plot(kind="bar", ax=ax, rot=0, color=["#2853B8", "#8FA8DC", "#E07A2E"])
    ax.set_ylabel("Samples"); ax.set_xlabel(""); ax.set_title("Samples per president and split")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_president_split.png"), dpi=200); plt.close(fig)
    per_title = full.groupby("group").size()
    stats["per_interview"] = {"n_interviews": int(per_title.size), "mean": float(per_title.mean()),
                              "max": int(per_title.max())}
    pc = pd.crosstab(full[full.split != "test"]["president"], full[full.split != "test"]["clarity_gold"],
                     normalize="index")[CLARITY]
    stats["clarity_by_president"] = pc.round(3).to_dict(orient="index")
    save_json(stats, os.path.join(RESULTS, "eda_stats.json"))
    log("EDA done")


if __name__ == "__main__":
    main()
