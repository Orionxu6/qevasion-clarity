"""Transfer using the two-dimensional space of source-head log odds and its orthogonal complement.

Run after the frozen-feature step. Only 'fit' requires cached vectors and linear-head weights.
"""
from pathlib import Path
import argparse, hashlib, time, warnings
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from src.common import RESULTS, ROOT, CLARITY, WGM_LABELS, save_json
from .choice import SEEDS
from .audit import read,js,digest,numeric,assert_close
from .frozen import ordered, DRAWS, BUDGETS, ORIGINS
from .frozen_eval import check_plan
from .results import score,cols

TYPES=("full","span","residual","random","random_residual")
EXTRA=TYPES[1:]
PARTS=("base",*TYPES,*("shared_"+k for k in EXTRA))
N_FITS=len(DRAWS)*len(BUDGETS)*(1+(len(PARTS)-1)*len(SEEDS))
assert N_FITS==1344
PAIRS=(("full","span"),("residual","span"),("full","residual"),("span","random"),
       ("residual","random_residual"),("full","base"))
PAIRS+=(("full","shared_residual"),("shared_residual","shared_span"),("full","shared_span"),
        ("shared_span","shared_random"),("shared_residual","shared_random_residual"))
PAIRS+=tuple(("shared_"+k,k) for k in EXTRA)
SUFFIX="frozen/subspace"
def decompose(x,Q):
    assert x.ndim==2 and Q.shape==(x.shape[1],2) and x.dtype==np.float64
    low=x@Q
    rest=x-low@Q.T
    return low,rest

def space(w):
    delta=w[[0,2]]-w[1]
    assert np.linalg.matrix_rank(delta)==2
    q=np.linalg.qr(delta.T,mode="reduced")[0]
    assert np.max(np.abs(q.T @ q - np.eye(2)))<1e-10
    return q,delta

def source_geometry(x,weights,bias):
    Q,D=space(weights)
    lo,rest=decompose(x,Q)
    logit=x@weights.T+bias
    diff=logit[:,[0,2]]-logit[:,1:2]
    restored=lo@(Q.T@D.T)+(bias[[0,2]]-bias[1])
    p=softmax(logit,axis=1)
    reconstructed=softmax(np.column_stack([restored[:,0],np.zeros(len(lo)),restored[:,1]]),axis=1)
    err=dict(rank=int(np.linalg.matrix_rank(D)),
             orthogonality=float(abs(Q.T @ Q - np.eye(2)).max()),
             residual_logit_difference=float(abs(rest@D.T).max()),
             reconstruction=float(abs(diff-restored).max()),
             probability_reconstruction=float(abs(reconstructed-p).max()),
             energy_error=float(abs(np.sum(lo**2,1)+np.sum(rest**2,1)-np.sum(x**2,1)).max()))
    assert max(v for k,v in err.items() if k!="rank")<1e-8
    return lo,rest,p,err

def standard(train,test):
    mu=train.mean(axis=0)
    u=train-mu
    rms=float(np.sqrt(np.sum(u**2,axis=1).mean()))
    assert np.isfinite(rms) and rms>0
    return u/rms,(test-mu)/rms,rms

def scaled_views(variants,bases,keep):
    """The same projection either normalizes itself, or shares the full training RMS."""
    end=len(keep)
    if set(variants)=={"base"}:
        xx=variants["base"]
        u,v,s=standard(xx[:end][keep],xx[end:])
        yield "base",u,v,s,s,0.
        return
    assert tuple(variants)==TYPES
    xx=variants["full"]
    xtrain,xtest,scale=standard(xx[:end][keep],xx[end:])
    yield "full",xtrain,xtest,scale,scale,0.
    rms={}
    for k in EXTRA:
        x=variants[k]
        u,v,s=standard(x[:end][keep],x[end:])
        rms[k]=s
        yield k,u,v,s,scale,0.
        # Verify on every fit and test vector. The projection matrices are orthonormal.
        common_fit,common_test=u*(s/scale),v*(s/scale)
        q=bases["random" if k.startswith("random") else "source"]
        idx=1 if k.endswith("residual") else 0
        independent=decompose(xtrain,q)[idx]
        err_train=np.abs(common_fit-independent).max()
        independent=decompose(xtest,q)[idx]
        err_test=np.abs(common_test-independent).max()
        error=float(max(err_train,err_test))
        assert error<1e-9
        yield "shared_"+k,common_fit,common_test,scale,scale,error
    for a,b in (("span","residual"),("random","random_residual")):
        np.testing.assert_allclose(rms[a]**2+rms[b]**2,scale**2,rtol=2e-11,atol=1e-12)

def optimality(model,x,y):
    """Infinity norm of the independently evaluated gradient at the returned solution."""
    n=len(y)
    counts=np.bincount(y,minlength=2)
    assert min(counts)>0 and model.class_weight=="balanced" and model.C==1. and model.fit_intercept
    coef=model.coef_.reshape(-1)
    bias=float(model.intercept_[0])
    from scipy.special import expit
    p=expit(x@coef+bias)
    residual=(p-y)/(2*counts[y])
    gw=x.T@residual+coef/n
    return float(max(np.max(np.abs(gw)),abs(residual.sum())))

def verify_math():
    rng=np.random.default_rng(20261227)
    n,d=80,12
    x=rng.normal(size=(n,d))
    w=rng.normal(size=(3,d))
    b=rng.normal(size=3)
    z,v,p,_=source_geometry(x,w,b)
    expected=softmax(x@w.T+b,axis=1)
    np.testing.assert_allclose(p,expected,rtol=0,atol=1e-12)
    wx=w+rng.normal(size=(1,d))
    _,r2,p2,_=source_geometry(x,wx,b+0.7)
    np.testing.assert_allclose(p2,p,rtol=0,atol=1e-12)
    np.testing.assert_allclose(r2,v,rtol=0,atol=1e-12)
    q,_=space(w)
    np.testing.assert_allclose(x,z@q.T+v,rtol=0,atol=1e-12)
    rp=softmax(v@w.T+b,axis=1)
    np.testing.assert_allclose(rp,np.broadcast_to(softmax(b),(n,3)),rtol=0,atol=1e-12)
    for a in (z,v,x):
        before,after,rms=standard(a[:30],a[30:])
        assert abs(np.sum(before**2,axis=1).mean()-1)<1e-10
        assert abs(before.mean(0)).max()<1e-10
        np.testing.assert_allclose(after*rms+a[:30].mean(0),a[30:],atol=1e-12)
    quad=np.linalg.qr(rng.normal(size=(d,2)),mode="reduced")[0]
    a,b=decompose(x,quad)
    parts=dict(full=x,span=z,residual=v,random=a,random_residual=b)
    fit=np.arange(52)%2==0
    streams={k:(u,t,s,r,e) for k,u,t,s,r,e in scaled_views(parts,{"source":q,"random":quad},fit)}
    assert set(streams)==set(PARTS)-{"base"}
    for half in (0,1):
        ref=streams["full"][half]
        lo=streams["shared_span"][half]
        high=streams["shared_residual"][half]
        np.testing.assert_allclose(ref,lo@q.T+high,rtol=0,atol=2e-12)
        assert max(float(np.abs(high@q).max()),float(np.abs(streams["shared_random_residual"][half]@quad).max()))<1e-12
    # Shifting or rescaling the test vectors cannot affect any fitted transformation.
    other={k:m.copy() for k,m in parts.items()}
    for k in other:other[k][len(fit):]*=7.0
    for k,u,t,s,r,e in scaled_views(other,{"source":q,"random":quad},fit):
        np.testing.assert_array_equal(streams[k][0],u)
        assert streams[k][2:4]==(s,r)
    for mag in (1.,1e-4):
        xs=x[:30]*mag
        labels=(np.arange(30)%3==0).astype(int)
        model=LogisticRegression(C=1.,solver="lbfgs",tol=1e-8,class_weight="balanced",max_iter=3000).fit(xs,labels)
        assert optimality(model,xs,labels)<1e-5
        assert model.n_iter_[0]>0
    print("Passed source shift, probability, orthogonality, gradient and both scaling tests.",flush=True)

def fit(root=Path(RESULTS)):
    import torch
    from .engine import source_state
    verify_math()
    warnings.filterwarnings("error",category=ConvergenceWarning)
    start=time.monotonic()
    z,sizes=check_plan(root)
    m=read(root/"checks/wgm_test_metadata.csv")
    out=root/SUFFIX
    out.mkdir(parents=True,exist_ok=True)
    y=numeric(z.label,WGM_LABELS)
    rows=[]
    diagnostics=[]
    labels=np.array(WGM_LABELS)
    score_vector={}
    for src in ORIGINS:
        with np.load(Path(ROOT)/"scratch/frozen"/(src+".npz"),allow_pickle=False) as file:
            assert file["order"].item()==ordered(z,m)
            x=file["cls"].astype(np.float64)
            assert x.shape==(len(z)+1720,768) and np.isfinite(x).all()
        seed=0
        if src!="base":
            seed=int(src.rsplit("_",1)[1])
            # Only tensors saved by the project's own trainer. They remain in the private scratch area.
            state=torch.load(source_state(seed),map_location="cpu",weights_only=True,mmap=True)
            w=state["heads.clarity.weight"].numpy().astype(np.float64)
            b=state["heads.clarity.bias"].numpy().astype(np.float64)
            assert w.shape==(3,768) and b.shape==(3,)
            del state
            lo,rest,p,checks=source_geometry(x,w,b)
            Q=space(w)[0]
            h=read(root/f"diagnostics/w_direct_s{seed}.csv")
            assert h.uid.equals(m.uid)
            ref=h[["source_p_"+c for c in CLARITY]].to_numpy()
            pred=p[len(z):]
            delta=abs(ref-pred)
            assert delta.max()<.02
            diagnostics.append(dict(seed=seed,**checks,versus_fp16_max=float(delta.max()),
                            versus_fp16_mean=float(delta.mean()),versus_fp16_label_changes=int(
                            np.count_nonzero(ref.argmax(1)!=pred.argmax(1)))))
        for dr in DRAWS:
            if src=="base":
                variants={"base":x}
                bases={}
            else:
                rng=np.random.default_rng(77000+dr)
                q=np.linalg.qr(rng.normal(size=(x.shape[1],2)),mode="reduced")[0]
                u,r=decompose(x,q)
                assert np.max(np.abs(r@q))<1e-10
                variants={"full":x,"span":lo,"residual":rest,"random":u,"random_residual":r}
                bases={"source":Q,"random":q}
            for n in BUDGETS:
                keep=z[f"rank{dr}"].between(1,n).values
                assert len(np.unique(y[keep]))==2
                ids=z.uid[keep].tolist()
                key=hashlib.sha256("\n".join(ids).encode()).hexdigest()
                for name,train,test,rms,ref,err in scaled_views(variants,bases,keep):
                    lr=LogisticRegression(C=1.,solver="lbfgs",tol=1e-8,class_weight="balanced",max_iter=3000,random_state=dr)
                    lr.fit(train,y[keep])
                    assert list(lr.classes_)==[0,1] and lr.n_iter_.max()<3000
                    maxgrad=optimality(lr,train,y[keep])
                    assert np.isfinite(maxgrad) and maxgrad<1e-4
                    pr=lr.predict_proba(test)
                    assert pr.shape==(len(m),2) and np.max(abs(pr.sum(1)-1))<1e-12 and np.isfinite(pr).all()
                    record=dict(variant=name,seed=seed,draw=dr,prompts=n,train=len(ids),fit_ids=key,
                              input_dim=train.shape[1],scale=rms,reference_rms=ref,projection_error=err,
                              tol=lr.tol,max_grad=maxgrad,iterations=int(lr.n_iter_.max()))
                    score_vector[len(rows)]=pr
                    rows.append(record)
        print("Fitted",len(rows),"classifiers",src,round(time.monotonic()-start,1),"s",flush=True)
    assert len(score_vector)==len(rows)==N_FITS
    # No target evaluation labels are used to choose classifiers, thresholds, or scaling.
    import gzip
    with gzip.open(out/"predictions.csv.gz","wt",encoding="utf-8",newline="",compresslevel=5) as stream:
        for j,pr in score_vector.items():
            pred=pr.argmax(1)
            d=pd.DataFrame(dict(index=j,id=m.uid,gold=m.gold,prediction=labels[pred],
                                probability=pr.max(1),p_compliance=pr[:,0],p_refusal=pr[:,1]))
            d.to_csv(stream,index=False,header=(j==0),float_format="%.17g")
    save_json(dict(fits=rows,geometry=diagnostics,seconds=time.monotonic()-start),out/"details.json")
    print("Recorded",len(rows)*len(m),"binary decisions.",flush=True)

def report(root):
    from .stats import counted
    z,sizes=check_plan(root)
    m=read(root/"checks/wgm_test_metadata.csv")
    target=numeric(m.gold,WGM_LABELS)
    out=root/SUFFIX
    meta=js(out/"details.json")
    raw=meta["fits"]
    assert len(raw)==N_FITS and {r["seed"] for r in meta["geometry"]}==set(SEEDS)
    for d in meta["geometry"]:
        assert d["rank"]==2 and d["versus_fp16_max"]<.02
        for k in ("orthogonality","energy_error","residual_logit_difference","reconstruction","probability_reconstruction"):
            assert 0<=d[k]<1e-8
    pd.DataFrame(meta["geometry"]).to_csv(root/"tables/space_geometry.csv",index=False)
    want=set((kind,seed,dr,n) for kind in PARTS for seed in ((0,) if kind=="base" else SEEDS)
           for dr in DRAWS for n in BUDGETS)
    seen=set()
    fits={}
    for dr in DRAWS:
        for n in BUDGETS:
            ids=z.uid[z[f"rank{dr}"].between(1,n)].tolist()
            fits[dr,n]=(len(ids),hashlib.sha256("\n".join(ids).encode()).hexdigest())
    rows=[]
    reader=pd.read_csv(out/"predictions.csv.gz",chunksize=len(m)*16,float_precision="round_trip",keep_default_na=False)
    for block in reader:
        for j,f in block.groupby("index",sort=False):
            r=raw[int(j)]
            choice,seed,dr,n=[r[k] for k in ("variant","seed","draw","prompts")]
            k=choice,seed,dr,n
            assert k in want and k not in seen and j==len(rows)
            seen.add(k)
            assert (r["train"],r["fit_ids"])==fits[dr,n]
            assert r["input_dim"]==(2 if choice.removeprefix("shared_") in ("span","random") else 768)
            assert r["scale"]>0 and r["reference_rms"]>0 and 0<=r["iterations"]<3000 and 0<=r["projection_error"]<1e-9
            assert r["tol"]==1e-8 and 0<=r["max_grad"]<1e-4
            assert f.id.tolist()==m.uid.tolist() and f.gold.tolist()==m.gold.tolist()
            pr=f[["p_compliance","p_refusal"]].to_numpy()
            assert np.isfinite(pr).all() and pr.min()>=0 and pr.max()<=1
            np.testing.assert_allclose(pr.sum(1),1,rtol=0,atol=1e-12)
            np.testing.assert_allclose(pr.max(1),f.probability,rtol=0,atol=1e-12)
            pred=pr.argmax(1)
            assert np.array_equal(np.asarray(WGM_LABELS)[pred],f.prediction)
            cm=np.bincount(target*2+pred,minlength=4).reshape(2,2)
            s=counted(cm)
            stats={"accuracy":float(s["Acc"])}
            for metric,abbr in [("F1","f1"),("P","p"),("R","r")]:
                stats["macro_"+abbr]=float(s[metric].mean())
                stats.update({f"{abbr}_{i}":v for i,v in enumerate(s[metric])})
            if j%50==0:
                official=score(target,pred,WGM_LABELS)
                for k,v in stats.items():assert_close(official[k],v)
            rows.append(dict(variant=choice,seed=seed,draw=dr,prompts=n,train=r["train"],scale=r["scale"],
                             reference_rms=r["reference_rms"],projection_error=r["projection_error"],
                             tol=r["tol"],iterations=r["iterations"],max_grad=r["max_grad"],
                             ties=int((pr[:,0]==pr[:,1]).sum()),near_ties=int((abs(pr[:,0]-pr[:,1])<1e-7).sum()),
                             **{f"cm{i}{j}":cm[i,j] for i in range(2) for j in range(2)},**stats))
    assert seen==want and len(rows)==N_FITS
    runs=pd.DataFrame(rows)
    assert runs.variant.str.startswith("shared_").sum()==576
    for (seed,dr,n),g in runs.groupby(["seed","draw","prompts"]):
        scale=g.set_index("variant")["scale"].to_dict()
        ref=scale["base" if not seed else "full"]
        assert (g.reference_rms==ref).all()
        if seed:
            assert all(scale["shared_"+k]==ref for k in EXTRA)
            for a,b in (("span","residual"),("random","random_residual")):
                np.testing.assert_allclose(scale[a]**2+scale[b]**2,ref**2,rtol=2e-11,atol=1e-12)
    runs.to_csv(root/"tables/space_runs.csv",index=False)
    # Seed averages within each draw, never a score of the average prediction.
    measurements=cols(2)
    draws=runs.groupby(["variant","prompts","draw","train"])[measurements].mean().reset_index()
    assert len(draws)==480
    draws.to_csv(root/"tables/space_draws.csv",index=False)
    top=[]
    diffs=[]
    for n in BUDGETS:
        arr={}
        for k in PARTS:
            frame=draws[(draws.variant==k)&(draws.prompts==n)].sort_values("draw")
            assert list(frame.draw)==list(DRAWS)
            arr[k]=frame.macro_f1.values
            averages={c:v for field in measurements for c,v in ((field,frame[field].mean()),(field+"_sd",frame[field].std(ddof=0)))}
            top.append(dict(variant=k,prompts=n,draws=len(DRAWS),min_train=frame.train.min(),
                        max_train=frame.train.max(),**averages))
        for left,right in PAIRS:
            x=arr[left]-arr[right]
            diffs.append(dict(prompts=n,a=left,b=right,draws=len(x),macro_delta=x.mean(),sd=x.std(ddof=0),
                               wins=int((x>1e-12).sum()),ties=int((abs(x)<=1e-12).sum()),
                               min_delta=x.min(),max_delta=x.max()))
    pd.DataFrame(top).to_csv(root/"tables/space_scores.csv",index=False)
    pd.DataFrame(diffs).to_csv(root/"tables/space_comparisons.csv",index=False)
    save_json(dict(sources=len(SEEDS),draws=len(DRAWS),budgets=list(BUDGETS),fits=len(rows),test=len(m),
                   decisions=len(rows)*len(m),max_reconstruction=max(t["reconstruction"] for t in meta["geometry"]),
                   shared_fits=576,max_projection_error=float(runs.projection_error.max()),
                   zero_steps=int(runs.iterations.eq(0).sum()),max_grad=float(runs.max_grad.max()),
                   ties=int(runs.ties.sum()),near_ties=int(runs.near_ties.sum()),
                   membership_hash=digest(root/"frozen/membership.csv")),root/"checks/subspace.json")
    print("Checked",len(rows),"frozen linear classifiers on",len(m),"target rows.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("test","fit","report"))
    args=p.parse_args()
    if not __debug__:raise RuntimeError("Run without -O for assertions.")
    if args.task=="test":verify_math()
    elif args.task=="fit":fit()
    else:report(Path(RESULTS))
