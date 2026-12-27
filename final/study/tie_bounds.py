"""Optimize one shared set of disputed strategy labels, with fixed predictions.

This is a post hoc sensitivity check only; see notes/tie_bounds.md. We maximize
and minimize a paired difference, never report the optimized scores as results.
"""
from itertools import product
from math import prod
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
from src.common import EVASION, CLARITY, RESULTS, save_json
from .audit import PARENT, read, numeric
from .choice import SEEDS
from .results import snapshot
from .stats import counted, compare

COMPARISONS=(("dual","fine"),("hier","fine"),("chunk","first"),("repeat","chunk"))

def paired(y,a,b,classes=9):
    """Independent score computation from confusion counts."""
    assert a.shape==b.shape and a.ndim==2 and a.shape[1]==len(y)
    def macro(pred):
        m=np.stack([np.bincount(y*classes+z,minlength=classes**2).reshape(classes,classes) for z in pred])
        return float(counted(m)["F1"].mean())
    return macro(a)-macro(b)

def bounds(y,a,b,ids,allowed,classes=9):
    """Use binary support selectors and an integral transportation subproblem.

    y contains one reference per row. ids may change to an element of allowed.
    For each class c let s[c,k] declare that k disputed rows receive c and let
    w[c,k,i] assign disputed row i in that support state. Conditional on s, both
    row demands and class capacities are integers. Thus imposing integrality
    only on s suffices. We verify the final assignment and its original score.
    """
    ids=np.asarray(ids,dtype=int)
    assert len(set(ids))==len(ids)==len(allowed) and a.shape==b.shape
    assert all(len(s)==len(set(s))>0 and min(s)>=0 and max(s)<classes for s in allowed)
    stable=np.ones(len(y),dtype=bool)
    stable[ids]=False
    coefs=[]
    binary=[]
    rowid=[]
    colid=[]
    nums=[]
    lows=[]
    highs=[]
    assignments=[[] for _ in ids]
    def new(coef,is_binary=False):
        coefs.append(coef)
        binary.append(int(is_binary))
        return len(coefs)-1
    def add(pairs,low,high):
        for index,value in pairs:
            rowid.append(len(lows)); colid.append(index); nums.append(value)
        lows.append(low); highs.append(high)
    for c in range(classes):
        possible=[i for i,s in enumerate(allowed) if c in s]
        required=sum(1 for i in possible if len(allowed[i])==1)
        fixed=int(((y==c)&stable).sum())
        states=[]
        for k in range(required,len(possible)+1):
            def contribution(model):
                denom=(model==c).sum(1)+fixed+k
                wt=np.divide(2.,denom,out=np.zeros(len(model)),where=denom>0)/(classes*len(model))
                return wt @ (model==c)
            coeff=contribution(a)-contribution(b)
            sk=new(float(coeff[(y==c)&stable].sum()),True)
            states.append((sk,1))
            if k==0:continue
            capacity=[(sk,-k)]
            for i in possible:
                w=new(float(coeff[ids[i]]))
                assignments[i].append((w,c))
                add([(w,1),(sk,-1)],-np.inf,0)
                capacity.append((w,1))
            add(capacity,0,0)
        add(states,1,1)
    for edges in assignments:
        add([(w,1) for w,_ in edges],1,1)
    mat=coo_matrix((nums,(rowid,colid)),shape=(len(lows),len(coefs))).tocsc()
    constraints=LinearConstraint(mat,lows,highs)
    def endpoint(sign):
        scale=100000.
        res=milp(sign*scale*np.asarray(coefs),integrality=np.array(binary),bounds=Bounds(0,1),
                 constraints=constraints,options={"mip_rel_gap":0.0,"presolve":True})
        if not res.success:raise RuntimeError(res.message)
        assert np.max(np.abs(res.x-np.round(res.x)))<1e-5
        labels=y.copy()
        for i,edges in enumerate(assignments):
            chosen=[c for w,c in edges if res.x[w]>.5]
            assert len(chosen)==1 and chosen[0] in allowed[i]
            labels[ids[i]]=chosen[0]
        value=paired(labels,a,b,classes)
        bound=sign*res.mip_dual_bound/scale
        assert abs(value-sign*res.fun/scale)<1e-8 and abs(value-bound)<1e-8
        return dict(change=value,dual_bound=bound,assignment=labels[ids].tolist())
    lo,hi=endpoint(1.),endpoint(-1.)
    assert lo["change"]<=hi["change"]+1e-10
    return lo,hi

def selftest():
    rng=np.random.default_rng(456)
    for trial in range(7):
        k=3 if trial<4 else 4
        n=16
        y=rng.integers(k,size=n)
        a,b=rng.integers(k,size=(2,3,n))
        ids=rng.choice(n,size=6,replace=False)
        allowed=[list(rng.choice(k,size=int(rng.integers(1,k+1)),replace=False)) for _ in ids]
        lo,hi=bounds(y,a,b,ids,allowed,k)
        values=[]
        for combo in product(*allowed):
            t=y.copy()
            t[ids]=combo
            values.append(paired(t,a,b,k))
        assert max(abs(lo["change"]-min(values)),abs(hi["change"]-max(values)))<1e-10

def run(root):
    selftest()
    meta=read(root/"checks/qe_test_metadata.csv")
    ref=numeric(meta.fine,EVASION)
    coarse=numeric(meta.gold,CLARITY)
    ids=np.flatnonzero(meta.fine_votes.to_numpy()==1)
    votes=np.stack([numeric(meta[f"vote{j}"],EVASION) for j in (1,2,3)],axis=1)
    assert len(meta)==308 and len(ids)==33 and np.array_equal(votes[ids,0],ref[ids])
    assert all(len(set(v))==3 for v in votes[ids])
    agree=np.flatnonzero(meta.fine_votes.to_numpy()>1)
    assert ((votes[agree]==ref[agree,None]).sum(1)>=2).all()
    assert np.array_equal(PARENT[ref[agree]],coarse[agree])
    fixed=read(root/"tables/hierarchy.csv")
    pred={}
    for name in sorted({n for pair in COMPARISONS for n in pair}):
        p=[]
        for seed in SEEDS:
            d,probs,_,_=snapshot(root,name,seed,"fine")
            assert d.uid.equals(meta.uid)
            p.append(probs["fine"].argmax(1))
        pred[name]=np.stack(p)
    results=[]
    proofs=[]
    per_seed=[]
    variability=[]
    for a,b in COMPARISONS:
        for kind,selection in [("all",np.arange(len(ref))),("majority",agree)]:
            r=compare(ref[selection],pred[a][:,selection],pred[b][:,selection],meta.interview.to_numpy()[selection],9)
            variability.append(dict(a=a,b=b,block=kind,**r))
    pd.DataFrame(variability).to_csv(root/"tables/fine_tie_samples.csv",index=False)
    for rule in ["any","same_parent"]:
        allowed=[[int(v) for v in votes[i] if rule=="any" or PARENT[v]==coarse[i]] for i in ids]
        assert all(allowed)
        start=ref.copy()
        start[ids]=[s[0] for s in allowed]
        if rule=="same_parent":assert np.array_equal(PARENT[start],coarse)
        size=prod(len(s) for s in allowed)
        for a,b in COMPARISONS:
            x,z=pred[a],pred[b]
            lo,hi=bounds(ref,x,z,ids,allowed)
            if (a,b)==("repeat","chunk"):
                for seed,p,q in zip(SEEDS,x,z):
                    left,right=bounds(ref,p[None,:],q[None,:],ids,allowed)
                    per_seed.append(dict(rule=rule,a=a,b=b,seed=seed,default_first_column=paired(ref,p[None,:],q[None,:]),
                                 first_allowed=paired(start,p[None,:],q[None,:]),min_delta=left["change"],max_delta=right["change"]))
            def initial(name):
                t=fixed.loc[(fixed.model==name)&(fixed["select"]=="fine"),"f1_9"]
                return float(t.item())
            observed=paired(ref,x,z)
            assert abs(observed-(initial(a)-initial(b)))<1e-10
            first_ok=paired(start,x,z)
            assert lo["change"]-1e-10<=first_ok<=hi["change"]+1e-10
            results.append(dict(rule=rule,a=a,b=b,n=len(meta),seeds=len(SEEDS),ties=len(ids),
                         decisions=sum(len(s)>1 for s in allowed),patterns=size,default_first_column=observed,
                         first_allowed=first_ok,min_delta=lo["change"],max_delta=hi["change"],
                         residual=max(abs(r["dual_bound"]-r["change"]) for r in (lo,hi))))
            proofs.append(dict(rule=rule,a=a,b=b,lower=lo,upper=hi))
            print("Sensitivity",rule,a,b,f'{lo["change"]:+.6f}..{hi["change"]:+.6f}',flush=True)
    pd.DataFrame(results).to_csv(root/"tables/fine_tie_bounds.csv",index=False)
    pd.DataFrame(per_seed).to_csv(root/"tables/fine_tie_seeds.csv",index=False)
    save_json(dict(classes=EVASION,tie_indices=ids.tolist(),endpoints=proofs),root/"checks/fine_tie_witnesses.json")

def window_folds(root):
    from .results import score
    m=read(root/"checks/qe_pool_metadata.csv")
    truth=numeric(m.fine,EVASION)
    mult=m.n_chunks.to_numpy()>1
    assert int(mult.sum())==989 and len(truth)==3448
    classes=len(EVASION)
    reports=[]
    predictions={}
    def report(model,block,mask,p,epoch=None):
        y=truth[mask]
        support=np.bincount(y,minlength=classes)
        reports.append(dict(model=model,block=block,n=len(y),sources=m.interview[mask].nunique(),
                 epoch=epoch if epoch is not None else "",**{f"n_{i}":n for i,n in enumerate(support)},
                 **score(y,p[mask],EVASION)))
    cuts=[("all",np.ones(len(truth),dtype=bool)),("multi",mult),("single",~mult)]
    for model in ("first","chunk","repeat"):
        p=np.full_like(truth,-1,dtype=int)
        for i in range(5):
            part=m.fold.to_numpy()==i
            loc=f"fold{i}_{model}"
            df,pr,epoch,_=snapshot(root,loc,42,"fine")
            assert df.uid.tolist()==m.uid[part].tolist()
            assert (df.gold_evasion.to_numpy()==m.fine.to_numpy()[part]).all()
            assert np.all(p[part]==-1)
            p[part]=pr["fine"].argmax(1)
            report(model,f"fold{i}",part,p,epoch)
        assert min(p)>=0
        predictions[model]=p
        for name,sel in cuts:report(model,name,sel,p)
    diffs=[]
    for name,sel in cuts:
        for a,b in (("chunk","first"),("repeat","chunk")):
            g=truth[sel]
            v,u=predictions[a][sel],predictions[b][sel]
            r=compare(g,v,u,m.interview.to_numpy()[sel],classes)
            assert abs(r["macro_delta"]-paired(g,v[None,:],u[None,:]))<1e-10
            diffs.append(dict(a=a,b=b,block=name,corrected=int(((v==g)&(u!=g)).sum()),
                              lost=int(((v!=g)&(u==g)).sum()),**r))
    pd.DataFrame(reports).to_csv(root/"tables/fine_windows.csv",index=False)
    pd.DataFrame(diffs).to_csv(root/"tables/fine_windows_diffs.csv",index=False)

if __name__=="__main__":run(Path(RESULTS))
