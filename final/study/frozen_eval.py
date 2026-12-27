"""Rebuild the additional zero-label and frozen-probe tables from predictions alone."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import CLARITY, WGM_LABELS, RESULTS, metrics, save_json
from .frozen import DRAWS,BUDGETS,LEX,ORIGINS,POOL,describe,ordered
from .audit import js,read,digest,matches,numeric,assert_close,probs
from .results import score,cols,rows_summary,save_panel
from .choice import SEEDS,select
from .stats import compare

EXPECTED="4d406a0abd4b99728ab648b73ade4d394fb337055fa12a57bd9a2b2d335c62c6"

def check_plan(root):
    d=root/"frozen"
    assert digest(d/"membership.csv")==EXPECTED
    z=read(d/"membership.csv")
    assert z.uid.is_unique and len(z)==10638
    sizes=describe(z)
    pd.testing.assert_frame_equal(sizes,read(d/"sizes.csv"))
    m=read(root/"checks/wgm_pool_metadata.csv")
    s=read(root/"checks/wgm_membership.csv")
    assert s.uid.equals(m.uid)
    sub=m[m.uid.isin(set(z.uid))]
    assert sub.uid.tolist()==z.uid.tolist() and sub.gold.tolist()==z.label.tolist()
    assert set(s.loc[sub.index,"s42_p100"])=={"fit"}
    assert m.prompt.isin(set(sub.prompt)).sum()==len(sub)
    assert np.array_equal(pd.factorize(sub.prompt,sort=False)[0],z.unit)
    return z,sizes

def verify_few(root,tight=False):
    d=root/"frozen"
    src=d/"tight" if tight else d
    prefix="tight" if tight else "frozen"
    z,sizes=check_plan(root)
    meta=read(root/"checks/wgm_test_metadata.csv")
    for name in ORIGINS:
        h=js(d/f"feature_{name}.json")
        assert h["order"]==ordered(z,meta) and h["source"]==name
        assert h["shape"]==[len(z)+len(meta),768]
        assert name=="base" or h["direct_agreement"]==1
    y=numeric(meta.gold,WGM_LABELS)
    u=js(src/"run.json")
    keys=["draw","prompts","model"]
    want={(j,n,k) for j in DRAWS for n in BUDGETS
          for k in [*LEX,*[a+"_"+b for a in ORIGINS for b in POOL]]}
    runs={tuple(r[k] for k in keys):r for r in u["runs"]}
    assert len(u["runs"])==len(runs) and set(runs)==want
    data=pd.read_csv(src/"predictions.csv.gz",float_precision="round_trip",low_memory=False)
    if tight:
        original=pd.read_csv(d/"predictions.csv.gz",float_precision="round_trip",low_memory=False)
        for k in ["id","gold","model","draw","prompts"]:assert data[k].equals(original[k])
        old={tuple(r[k] for k in keys):r for r in js(d/"run.json")["runs"]}
    assert len(data)==len(want)*len(meta)
    rows=[]
    seen=set()
    for key,x in data.groupby(keys,sort=False):
        dr,n,kind=key
        assert key in want and key not in seen
        seen.add(key)
        r=runs[key]
        assert r["rows"]==int(sizes.loc[(sizes.draw==dr)&(sizes.prompts==n),"rows"].iloc[0])
        assert x.id.tolist()==meta.uid.tolist() and x.gold.tolist()==meta.gold.tolist()
        p=probs(x,WGM_LABELS)
        v=p.argmax(1)
        assert np.array_equal(v,numeric(x.prediction,WGM_LABELS))
        assert_close(p.max(1),x.probability.values)
        matches(metrics(y,v,WGM_LABELS),r["test"])
        if kind.startswith("qe_"):
            _,s,pooling=kind.split("_")
            name="qe_"+pooling
            assert r["dim"]==768
        else:
            name=kind
            s=0
        extra={}
        if tight:
            assert all(r[k]==old[key][k] for k in ("draw","prompts","rows","model","dim"))
            assert r["tol"]==1e-8 and 0<=r["iteration"]<3000
            assert np.isfinite([r["start_gradient"],r["max_gradient"]]).all()
            if r["iteration"]==0: assert r["start_gradient"]<=r["tol"]+1e-12
            before=probs(original.iloc[x.index],WGM_LABELS)
            u0=before.argmax(1)
            damage=((u0==y)&(v!=y)).sum()
            benefit=((u0!=y)&(v==y)).sum()
            assert damage+benefit==(u0!=v).sum()
            extra=dict(tol=r["tol"],max_gradient=r["max_gradient"],start_gradient=r["start_gradient"],
                       changed=int(damage+benefit),gain=int(benefit),loss=int(damage),
                       max_shift=float(np.max(np.abs(p-before))))
        rows.append(dict(draw=dr,prompts=n,rows=r["rows"],model=name,source_seed=int(s),**extra,
                         dimensions=r["dim"],iteration=r["iteration"],called=int(v.sum()),
                         ties=int((p[:,0]==p[:,1]).sum()),near_ties=int((np.abs(p[:,0]-p[:,1])<1e-7).sum()),
                         min_refusal=float(p[:,1].min()),max_refusal=float(p[:,1].max()),
                         tn=int(((y==0)&(v==0)).sum()),fp=int(((y==0)&(v==1)).sum()),
                         fn=int(((y==1)&(v==0)).sum()),tp=int(((y==1)&(v==1)).sum()),
                         **score(y,v,WGM_LABELS)))
    assert want==seen
    table=root/"tables"
    question=[]
    for row in rows:
        if row["model"]!="question": continue
        b=z.loc[z[f"rank{row['draw']}"].between(1,row["prompts"])]
        matched=(b.groupby("unit").label.apply(lambda y:(y=="refusal").sum()*2==len(y)))
        question.append({**row,"mixed_equal":int(matched.sum()),"fully_equal":bool(matched.all())})
    pd.DataFrame(question).to_csv(table/f"{prefix}_questions.csv",index=False)
    pd.DataFrame(rows).to_csv(table/f"{prefix}_runs.csv",index=False)
    fields=["called",*cols(2)]
    # Each validation-selected source seed sees the same annotated subset. Average these first.
    bydraw=rows_summary(rows,["draw","prompts","rows","model"],fields)
    assert bydraw.shape[0]==12*4*7 and (bydraw.runs==np.where(bydraw.model.str.startswith("qe_"),3,1)).all()
    bydraw.to_csv(table/f"{prefix}_draws.csv",index=False)
    means=rows_summary(bydraw.to_dict("records"),["prompts","model"],["rows",*fields])
    assert means.runs.eq(12).all()
    means.to_csv(table/f"{prefix}.csv",index=False)
    if not tight:sizes.to_csv(table/"frozen_sizes.csv",index=False)
    comparison=[]
    for n,group in bydraw.groupby("prompts"):
        m=group.pivot(index="draw",columns="model",values="macro_f1")
        for a,b in [("qe_cls","base_cls"),("qe_mean","base_mean"),("qe_cls","qa"),("qe_cls","answer"),
                    ("qa","answer"),("qe_mean","qe_cls"),("base_mean","base_cls")]:
            diff=m[a]-m[b]
            assert np.isfinite(diff).all()
            comparison.append(dict(prompts=int(n),a=a,b=b,runs=len(diff),delta=diff.mean(),
                                   sd=diff.std(ddof=0),win=int((diff>0).sum()),loss=int((diff<0).sum()),
                                   min_delta=diff.min(),max_delta=diff.max()))
    pd.DataFrame(comparison).to_csv(table/f"{prefix}_comparisons.csv",index=False)
    print("Verified",len(want),prefix,"readouts,",len(data),"decisions")
    return dict(classifiers=len(want),predictions=len(data),draws=len(DRAWS),test_rows=len(meta),
                membership=EXPECTED,prompts=len(set(z.unit)))

def verify_direct(root,main_only=False):
    d=root/"frozen"
    m=read(root/"checks/wgm_test_metadata.csv")
    y=numeric(m.gold,WGM_LABELS)
    rows=[]
    pred={}
    keys=("single","main") if main_only else ("single","main","scale")
    common=(~(m.q_seen|m.a_seen)).values
    assert common.sum()==1710
    for key in keys:
        pred[key]=[]
        for s in SEEDS:
            if key=="single":
                name="single"
                x=read(root/f"diagnostics/w_direct_s{s}.csv").rename(columns={"uid":"id","pred":"prediction",
                                                   "pred_clarity":"source_decision"})
                cut=m.truncated.values
                empty=np.zeros(len(m),dtype=bool)
            else:
                choice=select(root,key)
                name=choice["winner"]
                j=js(d/f"{key}_s{s}.json")
                assert j["seed"]==s and j["configuration"]==name and j["rule"]==choice["key"]
                x=read(d/f"{key}_s{s}.csv")
                cut=x.truncated.values
                empty=x.prefix_only.values
                assert np.all(cut|~empty)
            assert m.uid.equals(x.id) and x.gold.equals(m.gold)
            a=probs(x,CLARITY,"source_p_")
            b=probs(x,WGM_LABELS)
            assert_close(b,np.stack([a[:,0]+a[:,1],a[:,2]],1))
            v=(a.argmax(1)==2).astype(int)
            assert np.array_equal(a.argmax(1),numeric(x.source_decision,CLARITY))
            assert np.array_equal(v,numeric(x.prediction,WGM_LABELS))
            pred[key].append(v)
            if key!="single":
                matches(metrics(y,v,WGM_LABELS),j["test"])
                assert_close(x.probability.values,b[np.arange(len(v)),v])
            for block,mask in [("all",np.ones(len(y),bool)),("no_overlap",common)]:
                u,q=y[mask],v[mask]
                s_alt=b[mask].argmax(1)
                rows.append(dict(model=key,setting=name,block=block,seed=s,n=len(u),truncated=int(cut[mask].sum()),
                                 prefix_only=int(empty[mask].sum()),called=int(q.sum()),
                                 sum_changed=int((q!=s_alt).sum()),sum_f1=score(u,s_alt,WGM_LABELS)["macro_f1"],
                                 tn=int(((u==0)&(q==0)).sum()),fp=int(((u==0)&(q==1)).sum()),
                                 fn=int(((u==1)&(q==0)).sum()),tp=int(((u==1)&(q==1)).sum()),
                                 **score(u,q,WGM_LABELS)))
    save_panel(root,"zero_source",rows,["block","model","setting","n","truncated","prefix_only"],
               ["called","sum_changed","sum_f1",*cols(2)])
    result=[]
    mask=np.ones(len(m),bool)
    for key in keys[1:]:
        for s in SEEDS:
            mask &= ~read(d/f"{key}_s{s}.csv").prefix_only.values
    for i,key in enumerate(keys):
        for before in keys[:i]:
            for block,index in [("all",np.ones(len(y),bool)),("visible_all",mask)]:
                result.append(dict(a=key,b=before,block=block,
                                 **compare(y[index],np.asarray(pred[key])[:,index],np.asarray(pred[before])[:,index],
                                           m.prompt.values[index],2)))
    pd.DataFrame(result).to_csv(root/"tables/zero_comparisons.csv",index=False)
    return dict(systems=list(keys),direct_readouts=len(rows)//2)

def run(root,main_only=False):
    root=Path(root)
    f=verify_few(root)
    if (root/"frozen/tight").exists():assert verify_few(root,tight=True)==f
    v=verify_direct(root,main_only)
    save_json({**v,**f},root/"checks/frozen.json")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--main-only",action="store_true")
    a=p.parse_args()
    run(a.root,a.main_only)
