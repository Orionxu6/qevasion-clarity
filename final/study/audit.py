"""Recompute validation, test, probability, model selection, subset and pairing invariants from CSVs."""
from functools import lru_cache
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from src.common import (RESULTS, CLARITY, EVASION, EVASION_TO_CLARITY, WGM_LABELS, C2I, E2I,
                        metrics, save_json)
from .choice import SEEDS

PARENT = np.array([C2I[EVASION_TO_CLARITY[e]] for e in EVASION])
P2C = np.eye(3)[PARENT]
LABS = {"direct":CLARITY,"hard":CLARITY,"marginal":CLARITY,"fine":EVASION,"target":WGM_LABELS}
HEAD = {"direct":"clarity","fine":"evasion","target":"refusal"}
INDEX = {k:{lab:i for i,lab in enumerate(v)} for k,v in LABS.items()}

@lru_cache(maxsize=512)
def read(path):
    return pd.read_csv(path,float_precision="round_trip",low_memory=False)

@lru_cache(maxsize=512)
def js(path):
    return json.loads(Path(path).read_text())

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def numeric(x,labs):
    a=pd.Series(x).map({lab:i for i,lab in enumerate(labs)})
    assert a.notna().all()
    return a.to_numpy(dtype=int)

def probs(df,labs,prefix="p_"):
    p=df[[prefix+lab for lab in labs]].to_numpy(dtype=float)
    assert np.isfinite(p).all() and np.min(p)>=-1e-9 and np.max(p)<1.000002
    assert np.max(np.abs(p.sum(axis=1)-1))<2e-6
    return p

def assert_close(a,b):
    assert np.allclose(a,b,atol=1e-10,rtol=1e-10),(a,b)

def matches(actual,saved):
    for k in ("macro_f1","macro_precision","macro_recall","accuracy","confusion_matrix"):
        assert_close(actual[k],saved[k])
    assert actual["labels"]==saved["labels"]
    for lab in saved["labels"]:
        for col in ("precision","recall","f1","support"):
            assert_close(actual["per_class"][lab][col],saved["per_class"][lab][col])

def decode(df):
    result={}
    for name,h in HEAD.items():
        if "pred_"+h not in df:
            continue
        labs=LABS[name]
        p=probs(df,labs,f"p_{h}_")
        assert (p.argmax(1)==numeric(df["pred_"+h],labs)).all()
        result[name]=p
    if "fine" in result:
        p=result["fine"]
        result["hard"]=P2C[p.argmax(1)]
        result["marginal"]=p@P2C
        for k in ("marginal","hard"):
            assert (result[k].argmax(1)==numeric(df["pred_"+k],CLARITY)).all()
        assert_close(probs(df,CLARITY,"p_marginal_"),result["marginal"])
        # With only Explicit under Clear Reply, grouping cannot make a new Reply.
        assert not np.any((result["marginal"].argmax(1)==0)&(result["hard"].argmax(1)!=0))
    assert result
    return result

def get_meta(root,tag,split):
    if tag.startswith(("clean_","matched_")):
        data=read(root/"checks"/f"qe_{split}_metadata.csv")
        if split=="test": return data
        files=js(root/"checks/source_rows.json")
        key="val" if split=="val" else tag.split("_")[0]+"_"+tag.split("_")[-1]
        return data.set_index("uid").loc[files[key]].reset_index()
    if "fold" in tag:
        f=int(tag.split("fold")[1].split("_")[0])
        x=read(root/"checks/qe_pool_metadata.csv")
        mat=read(root/"checks/fold_membership.csv")
        assert x.uid.tolist()==mat.uid.tolist()
        return x.loc[mat[f"fold{f}"]=={"train":"fit","val":"val","test":"out"}[split]].reset_index(drop=True)
    if tag.startswith(("w10_","w30_","w100_","old9k_")):
        if split=="test":
            return read(root/"checks/wgm_test_metadata.csv")
        if tag.startswith("old9k_"):
            if split=="val":
                return read(root/"transfer/retrain_tfidf_predictions_val.csv")
            return pd.DataFrame({"uid":[f"wgm-train-{i}" for i in range(9000)]})
        m=read(root/"checks/wgm_membership.csv")
        data=read(root/"checks/wgm_pool_metadata.csv")
        assert m.uid.tolist()==data.uid.tolist()
        pct=tag.split("_")[0][1:]
        key=f"{tag.split('_')[-1]}_p{pct}"
        return data.loc[m[key]=={"train":"fit","val":"val"}[split]].reset_index(drop=True)
    return read(root/"checks"/f"qe_{split}_metadata.csv")

def audit_one(root,d):
    tag=d.name
    record=js(d/"run.json")
    p=js(d/"progress.json")
    assert tag==record["tag"] and record["history"]==p["history"] and record["chosen"]==p["chosen"]
    target="refusal" in record["heads"]
    n=2 if target else 5
    assert len(p["history"])==n
    assert record["settings"]["epochs"]==n and record["effective_batch"]==16
    for split in ("train","val","test"):
        meta=get_meta(root,tag,split)
        assert meta.uid.is_unique and len(meta)==record["sizes"][split]
        assert hashlib.sha256(("\n".join(meta.uid)+"\n").encode()).hexdigest()==record["order_hash"][split]
    for h in p["chosen"]:
        rn=max(p["history"],key=lambda r:r["val"][h])
        assert rn["epoch"]==p["chosen"][h]
    asserts=0
    for split in ("val","test"):
        meta=get_meta(root,tag,split)
        epochs=list(range(1,n+1)) if split=="val" else sorted(set(p["chosen"].values()))
        assert {f"ep{i}_{split}.csv" for i in epochs}=={x.name for x in d.glob(f"ep*_{split}.csv")}
        for i in epochs:
            f=read(d/f"ep{i}_{split}.csv")
            assert f.uid.tolist()==meta.uid.tolist()
            proba=decode(f)
            scores={}
            for k,pp in proba.items():
                labs=LABS[k]
                y=meta["fine" if k=="fine" else "gold"]
                if k in HEAD:
                    assert y.tolist()==f["gold_"+HEAD[k]].tolist()
                m=metrics(numeric(y,labs),pp.argmax(1),labs)
                scores[k]=m["macro_f1"]
                if split=="test":
                    matches(m,record["test"][str(i)][k])
            if split=="val":
                if "direct" in scores and "fine" in scores:
                    scores["joint"]=(scores["direct"]+scores["fine"])/2
                assert set(scores)==set(p["history"][i-1]["val"])
                for k,v in scores.items():
                    assert_close(v,p["history"][i-1]["val"][k])
            asserts+=1
    if tag.startswith("scale_"):
        big=tag.startswith(("scale_large_","scale_mnli_"))
        if tag.startswith("scale_mnli_"):
            twin=js(d.parent/tag.replace("_mnli_","_large_")/"run.json")
            for k in ("head_init","order_hash","settings","seed","planned_steps","param_count"):
                assert record[k]==twin[k],(tag,k)
            assert record["source"]=="checkpoints/mnli/model.safetensors" and record["encoder_revision"]!=twin["encoder_revision"]
        assert record["param_count"]>300_000_000 if big else record["param_count"]<150_000_000
        assert record["hidden"]==(1024 if big else 768)
        assert record["gradient_checkpointing"] and record["settings"]["lr"]==1e-5
    if tag.startswith(("w10_","w30_","w100_")) and "_warm_" in tag:
        twin=js(d.parent/tag.replace("_warm_","_base_")/"run.json")
        for k in ("head_init","order_hash","settings","seed","planned_steps"):
            assert record[k]==twin[k],(tag,k)
        source=js(d.parent/f"single_s{record['seed']}"/"progress.json")["chosen"]["direct"]
        assert record["source"]==f"scratch/single_s{record['seed']}/ep{source}.pt"
    if tag.startswith(("hide_s","w10_budget_s","w100_hide_s")):
        twin=js(d.parent/(("w100_base_s" if target else "single_s")+str(record["seed"]))/"run.json")
        for k in ("head_init","settings","seed","planned_steps","param_count"):
            assert record[k]==twin[k],(tag,k)
        if "hide" in tag:
            assert record["control"]=="hide" and record["order_hash"]==twin["order_hash"]
        else:
            small=js(d.parent/tag.replace("_budget_","_base_")/"run.json")
            stat=js(root/"checks/budget_check.json")[f"budget_s{record['seed']}"]
            assert record["control"]=="budget" and record["order_hash"]==small["order_hash"]
            assert record["exposure_hash"]==stat["digest"] and stat["total"]==record["exposures_per_epoch"]==34147
            assert stat["attempts"]==record["planned_steps"]==4270
    if tag.startswith(("p1_","p2_")):
        a=js(d.parent/("p0"+tag[2:])/"run.json")
        for k in ("head_init","order_hash","pairing","settings","planned_steps"):
            assert a[k]==record[k]
    if tag.startswith(("first_s","chunk_s","repeat_s")) and (d.parent/f"first_s{record['seed']}"/"run.json").exists():
        twin=js(d.parent/f"first_s{record['seed']}"/"run.json")
        for k in ("head_init","order_hash","planned_steps"):
            assert record[k]==twin[k]
    if tag.startswith("fold") and record["mode"] in ("first","chunk","repeat"):
        twin=js(d.parent/f"{tag.split('_')[0]}_first_s42"/"run.json")
        for k in ("head_init","order_hash","planned_steps","param_count","effective_batch","seed"):
            assert record[k]==twin[k],(tag,k)
        assert {k:v for k,v in record["settings"].items() if k!="max_chunks"}=={
               k:v for k,v in twin["settings"].items() if k!="max_chunks"}
    return dict(tag=tag,epochs=n,files=asserts,train=record["sizes"]["train"],val=record["sizes"]["val"],
                test=record["sizes"]["test"],wall_sec=record["wall_sec"],params=record["param_count"],
                peak_MiB=record["peak_allocated_MiB"],peak_reserved_MiB=record["peak_reserved_MiB"],
                planned_updates=record["planned_steps"],skips=sum(v["skipped_amp_steps"] for v in p["history"]),
                init=record["head_init"],test_sec=sum(record["test_sec"].values()))

def expected(root=None):
    group=[f"{m}_s{s}" for m in ("single","weighted","answer","dual","fine","hier","first","chunk","repeat") for s in SEEDS]
    group.extend(f"{k}_single_s{s}" for k in ("p0","p1","p2") for s in SEEDS)
    group.extend(f"{m}_s42" for f in range(5) for m in (f"fold{f}_single",f"fold{f}_dual",f"fold{f}_hier",f"p0_fold{f}_single",f"p1_fold{f}_single",f"p2_fold{f}_single"))
    group.extend(f"fold{f}_{m}_s42" for f in range(5) for m in ("first","chunk","repeat"))
    group.extend(f"w{v}_{m}_s{s}" for v in (10,30,100) for m in ("warm","base") for s in SEEDS)
    from .choice import SINGLE_RUNS
    group.extend(f"{mode}_s{s}" for mode,seeds in SINGLE_RUNS.items() for s in seeds)
    if root is not None and (root/"tables/choice_main.json").exists():
        from .source_control import modes
        group.extend(f"{arm}_{m}_s{seed}" for arm in ("clean","matched") for m in modes(root) for seed in SEEDS)
    return set(group+["old9k_base_s42"])

def check_csv(f,meta,labs,direct=False):
    x=read(f)
    assert x.uid.is_unique and x.uid.tolist()==meta.uid.tolist()
    assert x.gold.tolist()==meta.gold.tolist()
    q=probs(x,labs)
    if direct:
        p=probs(x,CLARITY,"source_p_")
        assert (p.argmax(1)==numeric(x.pred_clarity,CLARITY)).all()
        y=(p.argmax(1)==2).astype(int)
        assert np.allclose(q[:,1],p[:,2]) and np.allclose(q[:,0],p[:,:2].sum(1))
    else:
        y=q.argmax(1)
    assert (y==numeric(x.pred,labs)).all()
    return metrics(numeric(x.gold,labs),y,labs)

def linear(root):
    files=0
    q=js(root/"qevasion/metrics_tfidf.json")
    for f in sorted((root/"qevasion").glob("*/predictions_*.csv")):
        split=f.stem.split("_")[-1]
        meta=get_meta(root,"single",split)
        matches(check_csv(f,meta,CLARITY),q[f.parent.name][split])
        files+=1
    t=js(root/"transfer/metrics_transfer_tfidf.json")
    for f in sorted((root/"transfer").glob("*predictions*.csv")):
        name=f.stem.split("_predictions")[0]
        split=f.stem.split("_")[-1]
        meta=get_meta(root,"old9k_base_s42",split)
        m=check_csv(f,meta,WGM_LABELS,name=="direct_tfidf")
        if split=="test":
            matches(m,t[name]["test"])
        else:
            assert_close(m["macro_f1"],t[name]["val_macro_f1"])
        files+=1
    for f in sorted((root/"linear").glob("*/*.csv")):
        tag=f.parent.name
        meta=get_meta(root,tag,f.stem)
        m=check_csv(f,meta,CLARITY if tag.startswith(("qe_","clean_","matched_","fold")) else WGM_LABELS)
        matches(m,js(f.parent/"run.json")[f.stem])
        files+=1
    for f in sorted((root/"diagnostics").glob("w_direct_s*.csv")):
        m=check_csv(f,get_meta(root,"old9k_base_s42","test"),WGM_LABELS,True)
        matches(m,js(f.with_suffix(".json"))["test"])
        files+=1
    return files

def run(root,partial=False):
    root=Path(root)
    (root/"tables").mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((root/"study").glob("*/run.json")):
        try:
            rows.append(audit_one(root,path.parent))
        except Exception as e:
            print(f"FAILED {path.parent.name}",flush=True)
            raise
    tags={v["tag"] for v in rows}
    pending=sorted(expected(root)-tags)
    assert not tags-expected(root)
    n_linear=linear(root)
    print(f"Audit: checked {len(rows)} complete training runs, {sum(x['files'] for x in rows)} snapshots; {n_linear} baseline/direct files; {len(pending)} pending")
    if not partial:
        assert not pending,pending
        assert n_linear==118,n_linear
    pd.DataFrame(rows).to_csv(root/"tables/resource_use.csv",index=False)
    save_json(dict(train_runs=len(rows),training_files=sum(x["files"] for x in rows),
                   remaining=pending,linear_and_direct_files=n_linear,
                   max_allocated_MiB=max((x["peak_MiB"] for x in rows),default=None),
                   total_job_hrs=sum(x["wall_sec"] for x in rows)/3600,
                   total_epochs=sum(x["epochs"] for x in rows)),root/"checks/audit.json")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    run(a.root,a.partial)
