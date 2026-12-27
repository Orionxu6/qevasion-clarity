"""Paired resampling of whole clusters, with equal scoring weight per fixed training seed."""
import numpy as np

B=10_000
BOOT_SEED=20261227

def counted(c):
    """F1, precision, recall for fixed classes, even if a class vanishes in a draw."""
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    actual=c.sum(axis=-1)
    called=c.sum(axis=-2)
    def div(num,den):
        return np.divide(num,den,out=np.zeros_like(num,dtype=float),where=den!=0)
    return {"F1":div(2*tp,actual+called),"P":div(tp,called),"R":div(tp,actual),
            "Acc":div(tp.sum(axis=-1),actual.sum(axis=-1))}

def _panel(pred,n,k):
    z=np.atleast_2d(pred).astype(int)
    assert z.ndim==2 and z.shape[1]==n and z.min()>=0 and z.max()<k
    return z

def _parts(y,p,g,k):
    n=int(g.max())+1
    cn=[np.bincount(g*k*k+y*k+r,minlength=n*k*k) for r in p]
    return np.stack(cn,axis=1).reshape(n,k*k,len(p)).reshape(n,-1)

def _scores(c,n_seeds,k):
    # (replicate, K*K*seeds) -> per-seed confusion -> mean of per-seed F1.
    x=c.reshape(-1,k,k,n_seeds).transpose(0,3,1,2)
    s=counted(x)
    f=s["F1"].mean(axis=1)
    return np.column_stack((f.mean(-1),s["Acc"].mean(1),f))

def _resample(parts,n_boot,seed):
    rng=np.random.default_rng(seed)
    # Repeated, identical cluster signatures are interchangeable; collapse to exact mass.
    uniq,counts=np.unique(parts,axis=0,return_counts=True)
    probs=counts/counts.sum()
    for offset in range(0,n_boot,500):
        m=min(500,n_boot-offset)
        w=rng.multinomial(len(parts),probs,size=m)
        yield w.astype(float)@uniq.astype(float)

def compare(y,a,b,groups,k,n_boot=B,seed=BOOT_SEED):
    y=np.asarray(y,dtype=int)
    assert len(y)>0 and 0<=y.min() and y.max()<k
    ids,g=np.unique(np.asarray(groups),return_inverse=True)
    a=_panel(a,len(y),k)
    b=_panel(b,len(y),k)
    assert len(ids)>=2 and len(g)==len(y)
    fa,fb=_parts(y,a,g,k),_parts(y,b,g,k)
    src=np.column_stack((fa,fb))
    def both(x):
        left=_scores(x[:,:fa.shape[1]],len(a),k)
        right=_scores(x[:,fa.shape[1]:],len(b),k)
        return left,right
    l,r=both(src.sum(axis=0,keepdims=True))
    diffs=[]
    for t in _resample(src,n_boot,seed):
        u,v=both(t)
        diffs.append(u-v)
    lo,hi=np.quantile(np.vstack(diffs),[.025,.975],axis=0)
    out={"n":len(y),"groups":len(ids),"draws":n_boot,"rng":seed}
    for i,name in enumerate(["macro","acc",*[f"f1_{x}" for x in range(k)]]):
        out.update({name+"_a":l[0,i],name+"_b":r[0,i],name+"_delta":l[0,i]-r[0,i],
                    name+"_lo":lo[i],name+"_hi":hi[i]})
    return out

def mean_difference(a,b,groups,n_boot=B,seed=BOOT_SEED):
    """Continuous paired rates, e.g. correctness of BOTH questions in a pair."""
    u,v=np.atleast_2d(a).astype(float),np.atleast_2d(b).astype(float)
    keys,g=np.unique(np.asarray(groups),return_inverse=True)
    assert u.shape[1]==v.shape[1]==len(g) and len(keys)>1
    diff=u.mean(axis=0)-v.mean(axis=0)
    parts=np.column_stack((np.bincount(g,weights=diff),np.bincount(g)))
    delta=np.concatenate([x[:,0]/x[:,1] for x in _resample(parts,n_boot,seed)])
    low,high=np.quantile(delta,[.025,.975])
    return dict(n=len(g),groups=len(keys),draws=n_boot,rng=seed,rate_a=u.mean(),rate_b=v.mean(),
                delta=diff.mean(),lo=low,hi=high)

def test_stats():
    from sklearn.metrics import f1_score, accuracy_score
    rng=np.random.default_rng(18)
    for k in (2,3,9):
        for n in (10,127):
            y=rng.integers(k,size=n)
            a=rng.integers(k,size=(3,n))
            b=rng.integers(k,size=n)
            g=np.arange(n)//3
            z=compare(y,a,b,g,k,n_boot=100)
            f=lambda p:f1_score(y,p,average="macro",labels=list(range(k)),zero_division=0)
            assert np.isclose(z["macro_delta"],np.mean([f(x) for x in a])-f(b))
            assert np.isclose(z["acc_delta"],np.mean(a==y)-accuracy_score(y,b))
            s=compare(y,a,a,g,k,n_boot=100)
            assert s["macro_hi"]==s["macro_lo"]==0
            # Reconstruct one cluster bootstrap by literal concatenation, including missing labels.
            ix=np.array([0,1,1,0,2])
            sample=np.concatenate([np.where(g==x)[0] for x in ix])
            counts=_parts(y,a,g,k)[ix].sum(0,keepdims=True)
            expected=np.mean([f1_score(y[sample],r[sample],average="macro",labels=np.arange(k),
                                       zero_division=0) for r in a])
            assert np.isclose(_scores(counts,3,k)[0,0],expected)
    print("independent point and resampled confusion checks passed")
if __name__=="__main__":
    test_stats()
