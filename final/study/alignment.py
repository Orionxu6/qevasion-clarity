"""Exact expected macro-F1 when the existing predictions for one answer are reassigned.

No model fitting or random approximation to the expectation. The separate
bootstrap resamples interviews. Details and scope in notes/alignment.md.
"""
from pathlib import Path
from itertools import permutations, product
import numpy as np
import pandas as pd
from src.common import CLARITY
from .audit import read,numeric
from . import pair_eval
from .choice import SEEDS
from .results import save_panel
from .stats import B,BOOT_SEED

SCORE=("macro","acc")
ORDER=("actual","expected","upper","gain","room")
def pieces(y,pred,b,g):
    """One row per interview. Columns retain the per-seed class denominators."""
    y=np.asarray(y)
    pred=np.atleast_2d(pred)
    assert y.shape==b.shape==g.shape and pred.shape[1]==len(y)
    assert set(np.unique(b))==set(range(b.max()+1))
    assert set(np.unique(g))==set(range(g.max()+1))
    assert all(z.min()>=0 and z.max()<3 for z in (y,pred))
    n=b.max()+1
    position=np.unique(b,return_index=True)[1]
    interview=g[position]
    assert np.array_equal(g,interview[b])
    bucket=np.bincount(b)[:,None]
    def counts(labels):
        return np.bincount(b*3+labels,minlength=n*3).reshape(n,3)
    def agg(arr):
        ans=np.zeros((int(g.max()+1),)+arr.shape[1:])
        np.add.at(ans,interview,arr)
        return ans
    true=counts(y)
    parts=[]
    for r in pred:
        calls=counts(r)
        hit=np.bincount(b*3+r,weights=(r==y).astype(float),minlength=n*3).reshape(n,3)
        mean=true*calls/bucket
        upper=np.minimum(true,calls)
        assert (upper>=mean-1e-9).all() and (upper>=hit).all()
        parts.append(agg(np.stack([true+calls,hit,mean,upper],axis=1)))
    return np.stack(parts,axis=1)

def score(x):
    """Draws, seeds, (denominator,actual,expectation,oracle), classes."""
    den=x[:,:,0:1,:]
    num=2*x[:,:,1:,:]
    f1=np.divide(num,den,out=np.zeros_like(num),where=den!=0).mean(axis=(1,3))
    acc=(num.sum(axis=3)/den.sum(axis=3)).mean(axis=1)
    point=np.stack([f1,acc],axis=-1)
    out=np.concatenate((point,point[:,0:1]-point[:,1:2],point[:,2:3]-point[:,0:1]),axis=1)
    assert np.all(out[:,4]>=-1e-12)
    return out

def panel(root,m,models,split,case,rows,intervals,draws=B):
    b=pd.factorize(pd.MultiIndex.from_frame(m[["interview","answer"]]))[0]
    g=pd.factorize(m.interview)[0]
    y=numeric(m.gold,CLARITY)
    groups=int(g.max()+1)
    n=len(m)
    if "fold" in m:
        assert m.groupby("interview").fold.nunique().max()==1
    mixed=m.groupby(["interview","answer"]).gold.nunique()
    info=dict(source=split,block=case,n=n,interviews=groups,units=len(mixed),mixed=int((mixed>1).sum()))
    rng=np.random.default_rng(BOOT_SEED)
    w=rng.multinomial(groups,np.full(groups,1./groups),size=draws)
    distribution={}
    for name,probs in models.items():
        p=probs.argmax(2)
        parts=pieces(y,p,b,g)
        assert parts.shape[0]==groups
        point=score(parts.sum(0)[:,None])
        if name=="lr_answer" or (name=="answer_direct" and case=="equal_prefix"):
            assert np.allclose(point[:,3:],0,atol=1e-12)
        for j,val in enumerate(point):
            seed=SEEDS[j] if len(point)==3 else ("42" if split=="oof" else "fixed")
            record={**info,"name":name,"seed":seed}
            for i,stat in enumerate(ORDER):
                for k,metric in enumerate(SCORE):
                    record[metric+"_"+stat]=val[i,k]
            # Class totals allow a public check of both scores without row labels.
            for idx,stat in enumerate(("denominator","hits","expected_hits","upper_hits")):
                for c,s in enumerate(parts[:,j,idx,:].sum(axis=0)):
                    record[f"{stat}_{c}"]=s
            rows.append(record)
        sampled=score((w @ parts.reshape(groups,-1)).reshape((draws,)+parts.shape[1:]))
        distribution[name]=(point[:,3,:].mean(0),sampled[:,3,:])
    pairs=[(name,"zero") for name in distribution]
    pairs.extend([("p1_single_direct","p0_single_direct"),("p2_single_direct","p1_single_direct"),("p2_single_direct","single_direct"),
                  ("p2_single_direct","p0_single_direct"),("first_direct","lr_question"),
                  ("first_direct","single_direct")])
    distribution["zero"]=(np.zeros(2),np.zeros((draws,2)))
    for name,ref in pairs:
        if name not in distribution or ref not in distribution:continue
        delta,dist=[v-u for v,u in zip(distribution[name],distribution[ref])]
        lo,hi=np.quantile(dist,[.025,.975],axis=0)
        report={**info,"a":name,"b":ref,"draws":draws,"rng":BOOT_SEED}
        for k,metric in enumerate(SCORE):
            report.update({metric+"_delta":delta[k],metric+"_lo":lo[k],metric+"_hi":hi[k]})
        intervals.append(report)

def exhaustive():
    """Enumerate both a homogeneous block and blocks with two or three distinct classes."""
    from sklearn.metrics import f1_score
    y=np.array([0,1,1,0,1,2,2,2])
    pred=np.array([[0,0,1,0,1,1,2,2],[2,1,1,2,0,1,0,1],[0]*8])
    b=np.array([0]*3+[1]*3+[2]*2)
    g=np.array([0]*6+[1]*2)
    allp=score(pieces(y,pred,b,g).sum(0)[:,None])
    for orig,expected in zip(pred,allp):
        trial=[]
        for samples in product(*(permutations(orig[b==j]) for j in range(3))):
            p=np.concatenate(samples)
            trial.append([f1_score(y,p,average="macro",labels=[0,1,2],zero_division=0),(y==p).mean()])
        arr=np.array(trial)
        want=np.array([arr[0],arr.mean(0),arr.max(0)])
        np.testing.assert_allclose(expected,np.vstack((want,want[0]-want[1],want[2]-want[0])),rtol=0,atol=1e-12)
    # Fixed labels when both gold and predictions lack a class.
    sub=score(pieces(y[:3],pred[:1,:3],b[:3],g[:3]).sum(0)[None,:])
    assert np.isclose(sub[0,0,0],4/9)

def run(root,choices,partial=False,draws=B):
    root=Path(root)
    exhaustive()
    rows,comparisons=[],[]
    test=read(root/"checks/qe_test_metadata.csv")
    p=pair_eval.original(root,test,choices,partial)
    panel(root,test,p,"test","all",rows,comparisons,draws)
    if not partial:
        pe,me=pair_eval.equal_prefix(root,test,read(root/"checks/qe_test_pairs.csv"),choices)
        panel(root,me,pe,"test","equal_prefix",rows,comparisons,draws)
    m=read(root/"checks/qe_pool_metadata.csv")
    models=pair_eval.get_oof(root,m,partial)
    panel(root,m,models,"oof","all",rows,comparisons,draws)
    clean=m.groupby(["interview","pair"]).gold.transform("nunique").eq(1)
    keep=(clean&m.pair_len.le(512)&m.template_len.le(512)&~m.answer_seen_in_fold).to_numpy()
    panel(root,m.loc[keep].reset_index(drop=True),{k:v[:,keep,:] for k,v in models.items()},
          "oof","uncut_unseen",rows,comparisons,draws)
    keys=["source","block","name","n","interviews","units","mixed"]
    panel_df=save_panel(root,"alignment",rows,keys,[metric+"_"+stat for metric in SCORE for stat in ORDER])
    pd.DataFrame(comparisons).to_csv(root/"tables/alignment_comparisons.csv",index=False)
    for metric in SCORE:
        assert (panel_df[metric+"_gain"]<=1+1e-12).all()
        assert np.allclose(panel_df[metric+"_upper"]-panel_df[metric+"_actual"],panel_df[metric+"_room"])
        assert np.allclose(panel_df[metric+"_actual"]-panel_df[metric+"_expected"],panel_df[metric+"_gain"])
    print("Checked allocation of predictions to questions:",len(rows),"runs,",len(comparisons),"contrasts")
    return panel_df

if __name__=="__main__":
    import argparse
    from src.common import RESULTS
    from .audit import js
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    choices={k:js(a.root/f"tables/choice_{k}.json") for k in ("main","scale") if (a.root/f"tables/choice_{k}.json").exists()}
    run(a.root,choices,a.partial)

