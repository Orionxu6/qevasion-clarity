"""Generalization to held-out interviews and equal-size, stratified source controls."""
from pathlib import Path
import numpy as np
import pandas as pd

from src.common import CLARITY,EVASION,save_json,metrics
from .choice import SEEDS
from .audit import read,js,numeric,probs
from .results import cols,score,snapshot,save_panel,predictions
from .source_control import modes
from .stats import compare

def oof(root):
    d=read(root/"checks/qe_pool_metadata.csv")
    y=numeric(d.gold,CLARITY)
    yf=numeric(d.fine,EVASION)
    mat=read(root/"checks/fold_membership.csv")
    assert d.uid.equals(mat.uid)
    items=[("single","direct","direct"),("dual","direct","direct"),("dual","marginal","marginal"),
           ("hier","marginal","marginal"),*((f"p{i}_single","direct","direct") for i in range(3)),
           *((m,"direct","direct") for m in ("first","chunk","repeat")),
           *((f"lr_{v}","direct","direct") for v in ("question","answer","qa")),
           ("dual","fine","hard"),("dual","fine","marginal"),("hier","fine","hard"),
           ("hier","fine","marginal"),("dual","fine","fine"),("hier","fine","fine")]
    rows=[]
    pooled=[]
    prob={}
    evalrows=[]
    out=root/"ensembles"/"oof"
    out.mkdir(exist_ok=True,parents=True)
    for arm,rule,k in items:
        key=f"{arm}_{rule}_{k}" if rule!=k else f"{arm}_{k}"
        fine=k=="fine"
        labels=EVASION if fine else CLARITY
        g=yf if fine else y
        p=np.full((len(d),len(labels)),np.nan)
        for i in range(5):
            col=mat[f"fold{i}"]
            ids=col.eq("out").values
            assert (ids==d.fold.eq(i)).all()
            seen=set(d.loc[~ids,"interview"])
            assert not seen&set(d.loc[ids,"interview"])
            assert col.isin(["fit","val","out"]).all()
            model=f"{arm[:2]}_fold{i}_single" if arm.startswith(("p0_","p1_","p2_")) else f"fold{i}_{arm}"
            if arm.startswith("lr_"):
                path=root/"linear"/model
                df=read(path/"test.csv")
                readouts={k:probs(df,CLARITY)}
                e=0
                v={rule:js(path/"run.json")["val"]["macro_f1"]}
            else:
                df,readouts,e,v=snapshot(root,model,42,rule)
            assert list(df.uid)==list(d.uid[ids]) and np.isnan(p[ids]).all()
            p[ids]=readouts[k]
            rows.append(dict(name=key,fold=i,n=int(ids.sum()),interviews=d.interview[ids].nunique(),
                             chosen=e,val_selected=v[rule],**score(g[ids],p[ids].argmax(1),labels)))
        assert np.isfinite(p).all()
        prob[key]=p
        tmp=d[["uid","gold"]].copy()
        if fine: tmp["gold"]=d.fine
        tmp=predictions(tmp,p,labels)
        tmp["fold"]=d.fold
        if k=="hard":
            # Do not represent the discrete projection as calibrated three-way probabilities.
            tmp=tmp[["uid","gold","pred","fold"]]
        tmp.to_csv(out/f"{key}.csv",index=False)
        preds=p.argmax(1)
        for block,mask in [("all",np.ones(len(d),bool)),("no_fit_answer",~d.answer_seen_in_fold.to_numpy(bool))]:
            pooled.append(dict(name=key,block=block,n=int(mask.sum()),**score(g[mask],preds[mask],labels)))
        if fine: continue
        for speaker,sub in d.groupby("speaker"):
            mask=sub.index.to_numpy()
            evalrows.append(dict(name=key,speaker=speaker,n=len(mask),interviews=sub.interview.nunique(),
                                 **{f"n_{i}":int((g[mask]==i).sum()) for i in range(3)},
                                 **score(g[mask],preds[mask])))
    pd.DataFrame(rows).to_csv(root/"tables/oof_folds.csv",index=False)
    pd.DataFrame(pooled).to_csv(root/"tables/oof_pooled.csv",index=False)
    pd.DataFrame(evalrows).to_csv(root/"tables/oof_speakers.csv",index=False)
    f=pd.DataFrame(rows)
    summary=[]
    for key,g in f.groupby("name"):
        summary.append(dict(name=key,fold_mean=g.macro_f1.mean(),fold_sd=g.macro_f1.std(ddof=0),
                            fold_min=g.macro_f1.min(),fold_max=g.macro_f1.max()))
    pd.DataFrame(summary).to_csv(root/"tables/oof_mean.csv",index=False)
    comps=[]
    for a,b in [("dual_direct","single_direct"),("dual_marginal","single_direct"),
                ("dual_marginal","dual_direct"),("hier_marginal","single_direct"),
                ("first_direct","single_direct"),("chunk_direct","first_direct"),("repeat_direct","chunk_direct"),
                ("p2_single_direct","single_direct"),("hier_marginal","dual_marginal"),
                ("p1_single_direct","p0_single_direct"),("p2_single_direct","p0_single_direct"),("p2_single_direct","p1_single_direct"),
                ("p2_single_direct","lr_question_direct"),("lr_qa_direct","lr_answer_direct"),
                ("dual_fine_marginal","dual_fine_hard"),("hier_fine_marginal","hier_fine_hard")]:
        for label,ix in [("all",np.ones(len(d),bool)),("no_fit_answer",~d.answer_seen_in_fold.to_numpy(bool))]:
            r=compare(y[ix],prob[a][ix].argmax(1),prob[b][ix].argmax(1),d.interview.values[ix],3)
            comps.append(dict(a=a,b=b,block=label,**r))
    pd.DataFrame(comps).to_csv(root/"tables/oof_comparisons.csv",index=False)

def source(root,partial=False):
    root=Path(root)
    meta=read(root/"checks/qe_test_metadata.csv")
    y=numeric(meta.gold,CLARITY)
    base=js(root/"checks/source_splits.json")
    rows=[]
    panel={}
    candidates=[("majority","direct"),("lr","direct")]
    if not partial:
        c=js(root/"tables/choice_main.json")
        candidates.extend([("single","direct"),("dual","direct"),("dual","marginal"),("dual","same_hard"),("dual","same_marginal")])
        if (c["winner"],c["key"]) not in candidates:
            candidates.append((c["winner"],c["key"]))
    for model,key in candidates:
        name=model if model in ("lr","majority") else model+"_"+key
        for arm in ("clean","matched"):
            pred=[]
            for s in SEEDS:
                assert base[f"clean_s{s}"]["labels"]==base[f"matched_s{s}"]["labels"]
                assert base[f"clean_s{s}"]["fine"]==base[f"matched_s{s}"]["fine"]
                tag=f"{arm}_{model}"
                if model in ("lr","majority"):
                    loc=root/"linear"/f"{tag}_s{s}"
                    df=read(loc/"test.csv")
                    p=probs(df,CLARITY)
                    e,v=0,js(loc/"run.json").get("val",{}).get("macro_f1",None)
                else:
                    rule = "fine" if key.startswith("same_") else key
                    df,data,e,val=snapshot(root,tag,s,rule)
                    readout = key.removeprefix("same_")
                    p=data[readout]
                    v=val[readout]
                assert df.uid.tolist()==meta.uid.tolist()
                hat=p.argmax(1)
                pred.append(hat)
                rows.append(dict(name=name,arm=arm,seed=s,epoch=e,val_macro=v,**score(y,hat)))
            panel[arm+"_"+name]=np.array(pred)
    save_panel(root,"source",rows,["name","arm"],["val_macro",*cols(3)])
    contrasts=[]
    pairs=[("clean_"+k[6:],"matched_"+k[6:]) for k in panel if k.startswith("clean_")]
    if not partial:
        pairs.extend([("clean_dual_direct","clean_single_direct"),("clean_dual_marginal","clean_single_direct"),
                      ("clean_single_direct","clean_lr"),
                      ("clean_dual_same_marginal","clean_dual_same_hard"),
                      ("matched_dual_same_marginal","matched_dual_same_hard")])
        # Descriptive within-arm checks for the already selected main rule.
        for arm in ("clean","matched"):
            focal=f"{arm}_{c['winner']}_{c['key']}"
            for baseline in ("lr","single_direct"):
                other=f"{arm}_{baseline}"
                if focal!=other and (focal,other) not in pairs:
                    pairs.append((focal,other))
    for a,b in pairs:
        for cohort,subset in [("all",np.ones(len(y),bool)),("original_fit_url",meta.fit_interview.values),
                              ("novel",~(meta.fit_interview|meta.val_interview).values)]:
            res=compare(y[subset],panel[a][:,subset],panel[b][:,subset],meta.interview.values[subset],3)
            contrasts.append(dict(a=a,b=b,block=cohort,**res))
    pd.DataFrame(contrasts).to_csv(root/"tables/source_comparisons.csv",index=False)

def speakers(root,include_scale=True):
    m=read(root/"checks/qe_val_metadata.csv")
    gt=numeric(m.gold,CLARITY)
    assert read(root/"checks/qe_test_metadata.csv").speaker.nunique()==1
    arr={}
    for mode in ("tfidf_ng12_bal","majority"):
        arr[mode]=[numeric(read(root/"qevasion"/mode/"predictions_val.csv").pred,CLARITY)]
    for family in (["main","scale"] if include_scale else ["main"]):
        c=js(root/f"tables/choice_{family}.json")
        arr[family]=[snapshot(root,c["winner"],s,c["key"],"val")[1][c["key"]].argmax(1) for s in SEEDS]
    arr["single"]=[snapshot(root,"single",s,"direct","val")[1]["direct"].argmax(1) for s in SEEDS]
    rows=[]
    for sp,subset in m.groupby("speaker"):
        idc=subset.index.values
        for method,p in arr.items():
            for ix,pr in enumerate(p):
                rows.append(dict(name=method,speaker=sp,n=len(subset),interviews=subset.interview.nunique(),
                                 seed=SEEDS[ix] if len(p)==3 else 42,
                                 **{f"n_{i}":int((gt[idc]==i).sum()) for i in range(3)},
                                 **score(gt[idc],pr[idc])))
    save_panel(root,"validation_speakers",rows,["name","speaker","n","interviews","n_0","n_1","n_2"],cols(3))
