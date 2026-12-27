"""Recompute every fold and both readouts of the seven-fold paper replication without input text."""
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from src.common import CLARITY,EVASION,EVASION_TO_CLARITY,C2I,RESULTS,metrics,save_json,log
from .seven_design import ARMS,FOLDS,VIEWS,fingerprint
from .audit import read,js,assert_close,probs,numeric
from .stats import compare

PARENT=np.array([C2I[EVASION_TO_CLARITY[v]] for v in EVASION])
MAP=np.eye(3)[PARENT]
KIND=dict(coarse=CLARITY,fine=EVASION,hard=CLARITY,marginal=CLARITY)

def design(folder,meta,arm):
    m=read(folder/arm/"design.csv")
    z=js(folder/"design.json")
    assert z["fingerprints"][arm]==fingerprint(m)
    assert meta.uid.equals(m.uid) and meta.interview.equals(m.interview)
    args=dict(n_splits=7,shuffle=True,random_state=42)
    if arm=="row":
        folds=StratifiedKFold(**args).split(m,meta.gold)
    else:
        # sklearn uses sorted group keys. Reconstruct the ranking without original names.
        # If a redacted archive stores only group codes, check no groups cross folds instead.
        folds=((np.where(m.fold!=j)[0],np.where(m.fold==j)[0]) for j in FOLDS)
        assert m.groupby("interview").fold.nunique().max()==1
    for j,(a,b) in enumerate(folds,1):
        assert np.array_equal(np.where(m.fold==j)[0],b)
        assert np.array_equal(m.same_source.iloc[b],meta.interview.iloc[b].isin(meta.interview.iloc[a]))
        assert np.all(~meta.answer.iloc[b].isin(meta.answer.iloc[a])|m.same_response.iloc[b])
        assert np.all(~meta.pair.iloc[b].isin(meta.pair.iloc[a])|m.same_pair.iloc[b])
        assert meta.gold.iloc[b].nunique()==3
        assert meta.fine.iloc[b].nunique()==9
    assert m[["same_source","same_response","same_pair","shared_long"]].sum().tolist()==(
        [3422,2192,142,2049] if arm=="row" else [0,83,0,0])
    return m

def extract(path,m,fine=True):
    x=read(path)
    assert x.uid.is_unique and x.uid.tolist()==m.uid.tolist()
    out=[]
    for label,obs,labs in [("clarity","gold",CLARITY),("evasion","fine",EVASION)][:2 if fine else 1]:
        assert x["gold_"+label].tolist()==m[obs].tolist()
        p=probs(x,labs)
        assert np.array_equal(x["pred_"+label],np.array(labs)[p.argmax(1)])
        out.append(p)
    return out

def options(p):
    a={"coarse":p[0]}
    if len(p)>1:
        a.update(fine=p[1],hard=MAP[p[1].argmax(1)],marginal=p[1]@MAP)
    return a

def repacked(dest,m,p):
    d=m[["uid"]].copy()
    for head,prob in zip(("clarity","evasion"),p):
        labs=CLARITY if head=="clarity" else EVASION
        d["gold_"+head]=m["gold" if head=="clarity" else "fine"]
        d["pred_"+head]=np.array(labs)[prob.argmax(1)]
        for i,lab in enumerate(labs):d["p_"+lab]=prob[:,i]
    d.to_csv(dest,index=False,float_format="%.16g")
    read.cache_clear()
    reloaded=extract(dest,m,len(p)==2)
    for u,v in zip(reloaded,p):assert_close(u,v)

def review(folder,t,m,mat,arm,k):
    f=folder/arm/f"fold{k}"
    rec=js(f/"run.json")
    a=js(f/"progress.json")
    assert all(rec[q]==val for q,val in a.items())
    assert rec["seed"]==k+42 and rec["arm"]==arm and rec["fold"]==k
    assert rec["encoded"]=="1b701d6ac8ce0a93771edd727e529ad7152f70abfcf99710eeca7763ec26a3e1"
    assert rec["test_fingerprint"]=="baa32c1c906cf0c9b40e84a0bbbca38b6d2606e86fe5615cbbd49c3753f40547"
    assert rec["design"]==fingerprint(mat)
    assert rec["batch"]==8 and rec["epochs_max"]==15 and rec["patience"]==3 and rec["precision"]=="bf16"
    assert rec["learning_rate"]==1e-5 and rec["weight_decay"]==0.01
    assert rec["fit"]==len(m)-rec["val"] and rec["test_multi"]==101
    idx=np.flatnonzero(mat.fold==k)
    v=m.iloc[idx]
    assert len(v)==rec["val"]
    seen={}
    assert 4<=len(rec["history"])<=15
    chosen=0
    top=-np.inf
    for epoch,row in enumerate(rec["history"],1):
        assert epoch==row["epoch"] and epoch-chosen<=3
        assert 0<row["loss"]<1e3 and row["steps"]==math.ceil(rec["fit"]/8)
        arr=extract(f/f"val_{epoch:02}.csv",v)
        pair=[]
        for y,p,labs,key in zip((v.gold,v.fine),arr,(CLARITY,EVASION),("coarse","fine")):
            val=metrics(numeric(y,labs),p.argmax(1),labs)["macro_f1"]
            assert_close(val,row[key])
            pair.append(val)
        joint=np.mean(pair)
        assert_close(joint,row["joint"])
        if joint>top:
            top=joint
            chosen=epoch
        seen[epoch]=arr
    assert chosen==rec["chosen"] and (epoch-chosen==3 or epoch==15)
    test={s:extract(f/f"test_{s}.csv",t) for s in ("full","first")}
    n=read(f/"test_full.csv").windows.to_numpy()
    assert np.array_equal(n,read(f/"test_first.csv").windows.values) and sum(n>1)==101
    for u,v0 in zip(test["full"],test["first"]):
        assert np.array_equal(u[n==1],v0[n==1])
    return rec,{"fixed4":seen[4],"selected":seen[chosen]},test,n

NEURAL_FOLDS=(1,2,3)  # Ordered prefix only. No complete pooled neural predictions.

def build(root,linear_only=False):
    root=Path(root)
    folder=root/"seven"
    m=read(root/"checks/qe_pool_metadata.csv")
    t=read(root/"checks/qe_test_metadata.csv")
    report=root/"tables"
    report.mkdir(exist_ok=True)
    derived=folder/"combined"
    derived.mkdir(exist_ok=True)
    matrices={k:design(folder,m,k) for k in ARMS}
    reportrows=[]
    contrasts=[]
    results={}
    schedules=[]
    cache={}
    prediction={}
    runinfo={}
    mult=None
    foldrows=[]
    for arm,mat in matrices.items():
        arrays={}
        external={"full":[],"first":[]}
        for k in FOLDS:
            idx=np.flatnonzero(mat.fold==k)
            val=m.iloc[idx]
            arm_dir=folder/arm/f"fold{k}"
            pool={"lr_"+h:extract(arm_dir/f"lr_{h}.csv",val,False) for h in VIEWS}
            if not linear_only and k in NEURAL_FOLDS:
                rec,neural,test,count=review(folder,t,m,mat,arm,k)
                runinfo[arm,k]=rec
                if mult is None:mult=count>1
                else:assert np.array_equal(mult,count>1)
                pool.update(neural)
                for s,v in test.items():external[s].append(v)
                schedules.append(dict(arm=arm,fold=k,seed=rec["seed"],fit=rec["fit"],val=rec["val"],
                                     stop=len(rec["history"]),chosen=rec["chosen"],seconds=rec["seconds"],
                                     peak_mib=rec["peak_mib"],steps=sum(r["steps"] for r in rec["history"])))
            for model,vals in pool.items():
                if model.startswith("lr_"):
                    if model not in arrays:arrays[model]=[np.full((len(m),len(p[0])),np.nan) for p in vals]
                    for h,p in enumerate(vals):arrays[model][h][idx]=p
                for how,p in options(vals).items():
                    labs=KIND[how]
                    y=numeric(val.fine if how=="fine" else val.gold,labs)
                    score=metrics(y,p.argmax(1),labs)
                    foldrows.append(dict(arm=arm,fold=k,fit=len(m)-len(idx),val=len(idx),
                                         model=model,head=how,accuracy=score["accuracy"],macro_f1=score["macro_f1"]))
        for model,values in arrays.items():
            repacked(derived/f"{arm}_{model}.csv",m,values)
            prediction["pool",arm,model]=options(values)
        if not linear_only:
            for mode,items in external.items():
                assert len(items)==len(NEURAL_FOLDS)
                values=[np.mean(parts,axis=0) for parts in zip(*items)]
                repacked(derived/f"{arm}_{mode}.csv",t,values)
                prediction["external",arm,mode]=options(values)

    for (source,arm,model),allp in prediction.items():
        meta=m if source=="pool" else t
        blocks={"all":np.ones(len(meta),bool)}
        if source=="pool":
            blocks.update(no_shared_answer=~(matrices["row"].same_response|matrices["group"].same_response).values,
                          row_shared_answer=matrices["row"].same_response.values & ~matrices["group"].same_response.values,
                          no_shared_pair=~matrices["row"].same_pair.values)
        else:
            blocks.update(multi=mult,unseen=~(t.fit_interview|t.val_interview).values)
        for head,p in allp.items():
            labs=KIND[head]
            y=numeric(meta.fine if head=="fine" else meta.gold,labs)
            for block,r in blocks.items():
                v=p[r].argmax(1)
                score=metrics(y[r],v,labs)
                key=(source,arm,model,head,block)
                cache[key]=(y[r],v,meta.interview.values[r],len(labs))
                name="/".join(key)
                assert name not in results
                results[name]=score
                reportrows.append(dict(source=source,arm=arm,model=model,head=head,block=block,
                               rows=int(r.sum()),groups=meta.interview[r].nunique(),accuracy=score["accuracy"],
                               macro_f1=score["macro_f1"],n_changed="" if source=="pool" else
                               int(np.sum(prediction[source,arm,"first"][head][r].argmax(1)!=
                                          prediction[source,arm,"full"][head][r].argmax(1)))))
    for (source,arm,model,head,block),(y,v,g,nlabs) in cache.items():
        targets=[]
        if arm=="row":targets.append(("group",model,head,"row_minus_group"))
        if model=="full":targets.append((arm,"first",head,"full_minus_first"))
        if head=="marginal":targets.append((arm,model,"hard","marginal_minus_hard"))
        for other,next_model,next_head,what in targets:
            y1,v1,g1,nb=cache[source,other,next_model,next_head,block]
            assert np.array_equal(y,y1) and np.array_equal(g,g1) and nb==nlabs
            result=compare(y,v,v1,g,nlabs)
            contrasts.append(dict(source=source,arm=arm,model=model,head=head,block=block,comparison=what,
                               changed=int((v!=v1).sum()),improved=int(((v==y)&(v1!=y)).sum()),
                               worsened=int(((v!=y)&(v1==y)).sum()),**result))
    folds=pd.DataFrame(foldrows)
    folds.to_csv(report/"seven_folds.csv",index=False)
    mean=folds.groupby(["arm","model","head"],as_index=False).agg(
        folds=("fold","size"),macro_f1=("macro_f1","mean"),macro_f1_sd=("macro_f1",lambda x:x.std(ddof=0)),
        accuracy=("accuracy","mean"),accuracy_sd=("accuracy",lambda x:x.std(ddof=0)))
    assert (mean.folds==np.where(mean.model.str.startswith("lr_"),7,len(NEURAL_FOLDS))).all()
    mean.to_csv(report/"seven_means.csv",index=False)
    df=pd.DataFrame(reportrows)
    df.to_csv(report/"seven_scores.csv",index=False)
    pd.DataFrame(contrasts).to_csv(report/"seven_comparisons.csv",index=False)
    save_json(results,report/"seven_metrics.json")
    read(folder/"fold_sizes.csv").to_csv(report/"seven_sizes.csv",index=False)
    if not linear_only:
        assert {p.parent for p in folder.glob("*/fold*/run.json")}=={folder/a/f"fold{k}" for a in ARMS for k in NEURAL_FOLDS}
        for k in NEURAL_FOLDS:
            r,g=runinfo["row",k],runinfo["group",k]
            for tag in ["initial_heads","seed","encoded","test_fingerprint","batch","window_cap_per_microbatch"]:
                assert r[tag]==g[tag]
        pd.DataFrame(schedules).to_csv(report/"seven_schedule.csv",index=False)
        save_json({"training_runs":len(schedules),"cpu_control_runs":42,"executed_folds":list(NEURAL_FOLDS),
                   "complete_neural_oof":False,"design_folds":7,
                   "frozen_epoch":4,"test_per_fold":len(t),"metrics":len(results),
                   "paired_intervals":len(contrasts),"val_snapshots":sum(x["stop"] for x in schedules)},
                    root/"checks/seven.json")
    log(f"Verified {len(schedules)} partial seven-fold neural runs, 42 LR fits, {len(results)} metric panels")
    print(df[(df.block=="all") & (df["head"]=="coarse")].round(4).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--linear-only",action="store_true")
    a=p.parse_args()
    build(a.root,a.linear_only)
