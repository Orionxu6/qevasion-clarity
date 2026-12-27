"""One header per task and one record per run and test row. Gold stays in the local edition."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from src.common import RESULTS,CLARITY,WGM_LABELS,metrics,save_json
from .audit import js,read,numeric,probs
from .results import score,snapshot,cols
from .choice import SEEDS

def inputs(root,task,model,seed):
    """Unify all main readouts while preserving the original mapped decisions."""
    if task=="qe":
        labs=CLARITY
        if model.startswith("lr_"):
            df=read(root/"linear"/model.replace("lr_","qe_")/"test.csv")
        elif model.endswith("_ensemble") or model.endswith("_representative"):
            df=read(root/"ensembles"/(model.replace("_ensemble","_test")+".csv"))
        elif model=="majority" or model.startswith("tfidf_"):
            df=read(root/"qevasion"/model/"predictions_test.csv")
        else:
            m,k=model.rsplit("_",1)
            df,parts,ep,s=snapshot(root,m,seed,k)
            pp=parts[k]
            if "gold_clarity" in df:
                g=df.gold_clarity
            else:
                # A fine-only head has no coarse label column. Use the official coarse gold,
                # not a projection of a potentially tied vote on the evasion task.
                source=read(root/"checks/qe_test_metadata.csv")
                assert df.uid.equals(source.uid) and df.gold_evasion.equals(source.fine)
                g=source.gold
            return df.uid,g,pp.argmax(1),pp,None
    else:
        labs=WGM_LABELS
        base={"old9k_majority":"majority","old9k_lr":"retrain_tfidf","direct_lr":"direct_tfidf"}
        if model in base:
            df=read(root/"transfer"/(base[model]+"_predictions_test.csv"))
        elif model=="direct_single":
            df=read(root/f"diagnostics/w_direct_s{seed}.csv")
        elif model.endswith("_ensemble"):
            df=read(root/"ensembles"/(model.removesuffix("_ensemble")+"_test.csv"))
        elif model.rsplit("_",1)[-1] in ("majority","qa","answer","question"):
            df=read(root/f"linear/{model}_s{seed}/test.csv")
        else:
            df,parts,ep,s=snapshot(root,model,seed,"target")
            pp=parts["target"]
            return df.uid,df.gold_refusal,pp.argmax(1),pp,None
    prior=probs(df,CLARITY,"source_p_") if task=="wgm" and model.startswith("direct") else None
    return df.uid,df.gold,numeric(df.pred,labs),probs(df,labs),prior

def deliver(root,task,partial=False):
    root=Path(root)
    labs=CLARITY if task=="qe" else WGM_LABELS
    meta=read(root/f"checks/{task}_test_metadata.csv")
    out=root/"selected"/task
    out.mkdir(exist_ok=True,parents=True)
    tab="qe_results" if task=="qe" else "wgm"
    rows=read(root/f"tables/{tab}_runs.csv")
    if task=="wgm": rows=rows[rows.block=="all"]
    gold=numeric(meta.gold,labs)
    full=[]
    measures={}
    dc={}
    for _,row in rows.iterrows():
        name,seed=row["name"],str(row["seed"])
        uid,observed,pred,pp,prior=inputs(root,task,name,seed)
        assert uid.equals(meta.uid) and observed.equals(meta.gold)
        assert np.isfinite(pp).all() and np.allclose(pp.sum(1),1,atol=2e-6)
        if prior is None:
            assert (pred==pp.argmax(1)).all()
        else:
            assert np.allclose(pp[:,1],prior[:,2]) and np.allclose(pp[:,0],prior[:,:2].sum(1))
            assert np.array_equal(pred,(prior.argmax(1)==2).astype(int))
        m=metrics(gold,pred,labs)
        score_values=score(gold,pred,labs)
        for field in cols(len(labs)):
            assert abs(score_values[field]-row[field])<1e-10,(name,seed,field)
        frame=pd.DataFrame(dict(model=name,seed=seed,uid=uid,gold=observed,prediction=np.asarray(labs)[pred],
                               **{"p_"+c:pp[:,i] for i,c in enumerate(labs)}))
        frame["id"]=frame["uid"]
        frame["probability"]=[json.dumps(v,separators=(",",":")) for v in pp.tolist()]
        required=["id","gold","prediction","probability","model","seed","uid"]
        frame=frame[required+[v for v in frame if v not in required]]
        if prior is not None:
            for j,c in enumerate(CLARITY):
                frame["source_p_"+c]=prior[:,j]
        assert seed not in measures.setdefault(name,{})
        measures[name][seed]=m
        full.append(frame)
        if name in ("main_representative","main_ensemble","scale_representative","scale_ensemble",
                    "w100_base_ensemble","w100_warm_ensemble","tfidf_ng12_bal","majority"):
            loc=out/name
            loc.mkdir(exist_ok=True)
            # Standalone versions for the class. Keep named columns and ordered probabilities.
            show=frame.drop(columns=["uid"])
            show.to_csv(loc/"predictions.csv",index=False,float_format="%.16g")
            save_json(m,loc/"metrics.json")
        dc.setdefault(name,[]).append(pp)
    combined=pd.concat(full,ignore_index=True)
    assert not combined.duplicated(["model","seed","uid"]).any()
    combined.to_csv(out/"predictions.csv",index=False,float_format="%.16g")
    save_json(measures,out/"metrics.json")
    summary=read(root/f"tables/{tab}.csv")
    if task=="wgm": summary=summary[summary.block=="all"]
    assert set(summary.name)==set(measures)
    for _,row in summary.iterrows():
        block=rows[rows.name==row["name"]]
        assert len(block)==row["runs"]
        for k in cols(len(labs)):
            assert abs(row[k]-block[k].mean())<1e-11
            assert abs(row[k+"_sd"]-block[k].std(ddof=0))<1e-11
    if not partial:
        if task=="qe":
            for family in ("main",):
                win=js(root/f"tables/choice_{family}.json")
                selected=dc[win["winner"]+"_"+win["key"]]
                assert len(selected)==3
                np.testing.assert_allclose(np.mean(selected,axis=0),dc[family+"_ensemble"][0],atol=1e-13)
                np.testing.assert_allclose(selected[SEEDS.index(win["representative"])],
                                           dc[family+"_representative"][0],atol=1e-13)
        else:
            for prefix in ("w100_base","w100_warm"):
                assert len(dc[prefix])==3
                np.testing.assert_allclose(np.mean(dc[prefix],axis=0),dc[prefix+"_ensemble"][0],atol=1e-13)
    return dict(task=task,models=len(measures),configurations=len(full),records=len(combined),test_rows=len(meta))

def run(root,partial=False):
    result=[deliver(root,t,partial) for t in ("qe","wgm")]
    save_json(result,Path(root)/"checks/handoff.json")
    print("Selected readouts:",result)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    run(a.root,a.partial)
