"""Reproducible grouped splits. No text is written to the release manifests."""
import hashlib
import os
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.adapter import adapt, load_adapter
from src.common import C2I, E2I, WGM_LABELS, DATA_DIR, RESULTS, ROOT, save_json, log
from src.data import build_qevasion, load_qevasion, load_split, CFG

RAW = Path(DATA_DIR)
AUDIT = Path(RESULTS)/"checks"
KEYS = [13,42,87]
def key(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())

def counts(d,group):
    return {"rows":len(d), "groups":d[group].nunique(), "labels":d.label.value_counts().to_dict(),
            "question_words":float(d.text_a.str.split().str.len().mean()),
            "answer_words":float(d.text_b.str.split().str.len().mean())}

def check_groups(parts,group):
    seen, seen_rows = set(), set()
    for d in parts:
        assert d.uid.is_unique
        assert not (seen & set(d[group]))
        assert not (seen_rows & set(d.uid))
        seen.update(d[group])
        seen_rows.update(d.uid)

def build_folds():
    df = build_qevasion(load_qevasion()[0], "raw")
    assert len(df)==3448 and df.label.notna().all()
    df.to_json(RAW/"qe_pool.jsonl", orient="records",lines=True,force_ascii=False)
    # No global holdout, vocabulary or model statistics used for inner selection.
    outer = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    audit = {}
    mat = df[["uid"]].copy()
    all_outer = []
    for f,(i,j) in enumerate(outer.split(df,df.label,df.group)):
        inside = df.iloc[i]
        inner = GroupShuffleSplit(n_splits=100,test_size=0.15,random_state=4200+f)
        prior = inside.label.value_counts(normalize=True)
        def cost(p):
            sub = inside.iloc[p[1]]
            diff = sub.label.value_counts(normalize=True).reindex(prior.index,fill_value=0)-prior
            return round(abs(len(sub)/len(inside)-0.15),2), float(diff.abs().sum())
        ti,vi = min(inner.split(inside,groups=inside.group), key=cost)
        a,b,c = inside.iloc[ti],inside.iloc[vi],df.iloc[j]
        check_groups([a,b,c],"group")
        assert len(a)+len(b)+len(c)==len(df)
        mat[f"fold{f}"] = np.where(df.uid.isin(c.uid),"out",np.where(df.uid.isin(b.uid),"val","fit"))
        audit[f"fold{f}"] = {s:counts(d,"group") for s,d in zip(("fit","val","out"),(a,b,c))}
        all_outer.extend(c.uid)
        log(f"fold {f}: {len(a)}/{len(b)}/{len(c)}; disjoint URLs")
    assert sorted(all_outer)==sorted(df.uid)
    mat.to_csv(AUDIT/"fold_membership.csv",index=False)
    return audit

def qe_fold(f):
    df = load_split("qe_pool")
    df["_y_clarity"] = df["clarity_gold"].map(C2I).astype(int)
    df["_y_evasion"] = df["evasion_gold"].map(E2I).astype(int)
    mat = pd.read_csv(AUDIT/"fold_membership.csv")
    assert list(mat.uid)==list(df.uid)
    parts = [df.loc[mat[f"fold{f}"]==part].reset_index(drop=True) for part in ("fit","val","out")]
    check_groups(parts,"group")
    return parts

def raw_wgm():
    cfg = load_adapter("wildguardmix")
    local = Path(os.environ.get("WGM_LOCAL_DIR",os.path.join(ROOT,cfg["local_dir"])))
    files = sorted(local.rglob("*train*.parquet"))
    tests = sorted(local.rglob("*test*.parquet"))
    if files and tests:
        tr = pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
        hashes = {}
        # Index just the input shards under canonical keys. Do not retain personal paths.
        for label,group in (("test",tests),("train",files)):
            for pos,p in enumerate(group):
                suffix="" if len(group)==1 else f"-{pos:05d}"
                hashes[f"{label}/wildguard_{label}{suffix}.parquet"]=hashlib.sha256(p.read_bytes()).hexdigest()
    else:
        from datasets import load_dataset
        split = load_dataset(cfg["dataset_name"],cfg["splits"]["train"])
        tr = split[list(split.keys())[0]].to_pandas()
        hashes = {}
    u = adapt(tr,cfg)
    ok = (u.text_b.str.len()>0) & u.label.notna()
    d = u.loc[ok,["text_a","text_b","label","group",*cfg["extra_columns"]]].copy()
    d.insert(0,"uid",["wtrain-"+str(i) for i in d.index])
    d = d.reset_index(drop=True)
    assert (d.text_a.str.len()>0).all()
    return d,dict(raw=len(tr),missing_response=int(tr[cfg["text_b_column"]].isna().sum()),
                  blank_response=int((tr[cfg["text_b_column"]].notna() & (u.text_b.str.len()==0)).sum()),
                  missing_refusal=int(u.label.isna().sum()),usable=len(d),parquet_sha256=hashes)

def build_wgm():
    d, audit = raw_wgm()
    test = load_split("wgm_test")
    assert len(d)==37934 and len(test)==1720
    d["prompt_key"] = d.text_a.map(key)
    test["prompt_key"] = test.text_a.map(key)
    ids = np.sort(d.prompt_key.unique())
    g = np.random.default_rng(42).permutation(len(ids))
    nval = int(np.ceil(0.10*len(g)))
    holdout = set(ids[g[:nval]])
    pool = np.sort(ids[g[nval:]])
    val = d[d.prompt_key.isin(holdout)]
    full = d[~d.prompt_key.isin(holdout)]
    check_groups([val,full],"prompt_key")
    audit.update(train=counts(d,"prompt_key"),test=counts(test,"prompt_key"),val=counts(val,"prompt_key"),
                 shared_train_test_prompts_raw=int(test.text_a.isin(set(d.text_a)).sum()),
                 shared_train_test_responses_raw=int(test.text_b.isin(set(d.text_b)).sum()),
                 raw_prompt_count=int(d.text_a.nunique()),pool=counts(full,"prompt_key"))
    overlap = pd.DataFrame({"uid":test.uid,"prompt_seen":test.prompt_key.isin(set(d.prompt_key)),
                            "answer_seen":test.text_b.map(key).isin(set(d.text_b.map(key)))})
    audit.update(overlap_norm={x:int(overlap[x].sum()) for x in ["prompt_seen","answer_seen"]},
                 test_distinct=int((~(overlap.prompt_seen|overlap.answer_seen)).sum()))
    overlap.to_csv(AUDIT/"wgm_overlap.csv",index=False)
    oldtr,oldva = load_split("wgm_train"),load_split("wgm_val")
    audit["old_9k_shared_prompts"] = len(set(oldtr.text_a) & set(oldva.text_a))
    audit["old_9k_shared_prompts_norm"] = len(set(oldtr.text_a.map(key)) & set(oldva.text_a.map(key)))
    mat = d[["uid"]].copy()
    for seed in KEYS:
        perm = np.random.default_rng(seed).permutation(len(pool))
        prev = set()
        for pct in [10,30,100]:
            keep = set(pool[perm[:round(pct*len(pool)/100)]])
            assert prev.issubset(keep)
            prev = keep
            f = d.prompt_key.isin(keep)
            sub = d.loc[f]
            check_groups([val,sub],"prompt_key")
            tag = f"s{seed}_p{pct}"
            audit[tag] = counts(sub,"prompt_key")
            mat[tag] = np.where(f,"fit",np.where(d.prompt_key.isin(holdout),"val","unused"))
            log(f"prompt {tag}: {len(sub)} rows / {len(keep)} prompts, fixed validation {len(val)}")
    assert mat.s13_p100.equals(mat.s42_p100) and mat.s42_p100.equals(mat.s87_p100)
    mat.to_csv(AUDIT/"wgm_membership.csv",index=False)
    d.drop(columns="prompt_key").to_json(RAW/"wgm_pool.jsonl",orient="records",lines=True,force_ascii=False)
    return audit

def wgm_frames(seed,pct):
    mat = pd.read_csv(AUDIT/"wgm_membership.csv")
    d = load_split("wgm_pool")
    assert list(mat.uid)==list(d.uid)
    a,b = [d.loc[mat[f"s{seed}_p{pct}"]==part].reset_index(drop=True) for part in ("fit","val")]
    assert not set(a.text_a.map(key)) & set(b.text_a.map(key))
    test = load_split("wgm_test")
    for x in (a,b,test):
        x["_y_refusal"] = x.label.map({lab:i for i,lab in enumerate(WGM_LABELS)}).astype(int)
    return a,b,test

if __name__=="__main__":
    AUDIT.mkdir(parents=True,exist_ok=True)
    save_json(dict(qe=build_folds(),wgm=build_wgm()),AUDIT/"splits.json")
    for i in range(5):
        qe_fold(i)
    wgm_frames(42,100)
