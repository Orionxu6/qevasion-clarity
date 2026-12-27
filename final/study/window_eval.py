"""Recompute the post-hoc effect of late windows. No checkpoints or input text required."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from src.common import CLARITY,RESULTS,save_json
from .results import snapshot,save_panel,score,cols
from .audit import js,read,numeric,probs,assert_close
from .choice import SEEDS
from .stats import compare

def check_scores(x,tag):
    p=probs(x,CLARITY,tag+"p_")
    z=x[[tag+"logit_"+c for c in CLARITY]].to_numpy()
    exp=np.exp(z-z.max(1,keepdims=True))
    assert np.isfinite(z).all() and np.max(np.abs(p-exp/exp.sum(1,keepdims=True)))<2e-7
    return p

def table(root,main_only=False):
    root=Path(root)
    directory=root/"diagnostics/windows"
    meta=read(root/"checks/qe_test_metadata.csv")
    y=numeric(meta.gold,CLARITY)
    multi=meta.n_chunks.values>1
    assert (multi.sum(),int(np.sum(y[multi]==2)))==(101,1)
    names=["chunk","repeat"]
    if not main_only:names+=["scale_base_chunk","scale_large_chunk"]
    rows=[]
    contrasts=[]
    checks=[]
    for name in names:
        store=[]
        original="question" if name=="repeat" else "overlap"
        for seed in SEEDS:
            folder=directory/f"{name}_s{seed}"
            r=js(folder/"run.json")
            ref,p,ep,_=snapshot(root,name,seed,"direct")
            assert ref.uid.equals(meta.uid)
            assert ep==r["epoch"] and r["seed"]==seed and r["original"]==original
            assert r["multi"]==101 and r["test_rows"]==308
            matrices={}
            errors={}
            for label in ("overlap","question","mask"):
                x=read(folder/f"{label}.csv")
                assert x.uid.equals(meta.uid) and x.gold.equals(meta.gold) and x.windows.equals(meta.n_chunks)
                assert x.question_len.between(1,254).all()
                assert x.changed_fraction.between(0,1).all() and (x.changed_fraction[~multi]==0).all()
                h=check_scores(x,"")
                h0=check_scores(x,"first_")
                assert_close(h[~multi],h0[~multi])
                if "first" not in matrices:matrices["first"]=(h0,np.zeros(len(x)))
                else:assert_close(h0,matrices["first"][0])
                assert x.linear_residual.max()<=2e-5
                errors[label]=float(x.linear_residual.max())
                matrices[label]=(h,x.changed_fraction.values)
            observed=matrices[original][0]
            err=float(np.max(np.abs(observed-p["direct"])))
            assert err<=1e-6 and np.array_equal(observed.argmax(1),p["direct"].argmax(1))
            assert_close(err,r["probability_max_abs_error"])
            assert_close(max(errors.values()),r["max_linear_residual"])
            checks.append(dict(model=name,seed=seed,max_abs_error=err,max_linear_residual=max(errors.values())))
            for block,mask in (("all",np.ones(len(meta),bool)),("multi",multi)):
                base=matrices["first"][0].argmax(1)[mask]
                z=y[mask]
                for mode,(v,portion) in matrices.items():
                    q=v[mask].argmax(1)
                    scores=score(z,q)
                    rows.append(dict(model=name,seed=seed,original=original,mode=mode,block=block,n=int(mask.sum()),
                          correct=int((q==z).sum()),coordinate_change=float(portion[mask].mean()),
                          flips=int((base!=q).sum()),gain=int(((q==z)&(base!=z)).sum()),loss=int(((q!=z)&(base==z)).sum()),
                          common_f1=(scores["f1_0"]+scores["f1_1"])/2,**scores))
            store.append(matrices)
        for block,mask in (("all",np.ones(len(meta),bool)),("multi",multi)):
            preds={m:np.stack([item[m][0].argmax(1)[mask] for item in store]) for m in store[0]}
            for a,b in [(original,"first"),("question","overlap"),("question","mask"),("overlap","mask")]:
                c=compare(y[mask],preds[a],preds[b],meta.interview.values[mask],3)
                contrasts.append(dict(model=name,block=block,a=a,b=b,mean_net=c["acc_delta"]*c["n"],**c))
    keys=["model","original","mode","block","n"]
    agg=save_panel(root,"window_effects",rows,keys,["correct","coordinate_change","flips","gain","loss",
                                                    "common_f1",*cols(3)])
    pd.DataFrame(contrasts).to_csv(root/"tables/window_comparisons.csv",index=False)
    save_json(dict(checked=len(checks),files=3*len(checks),rows=3*len(checks)*len(meta),errors=checks),
              root/"checks/window_effects.json")
    print("Window checks",len(checks),"runs,",len(contrasts),"contrasts.")
    return agg

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--main-only",action="store_true")
    a=p.parse_args()
    table(a.root,a.main_only)
