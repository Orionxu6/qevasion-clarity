"""Can a fixed multiplicative bias imitate summing the probability of sibling leaves?"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import CLARITY,RESULTS
from .choice import SEEDS
from .results import save_panel, score, cols, snapshot
from .audit import PARENT, P2C, numeric, read, get_meta, assert_close
from .stats import compare

TEMPS=(1.,0.5,2.)
SIZE=P2C.sum(0)
assert np.array_equal(SIZE,[1,5,3])
def max_by_class(p):
    return np.stack([p[:,PARENT==i].max(axis=1) for i in range(3)],axis=1)

def bias(p):
    # E[s_c / m_c] uses validation predictions only. When s=m=0, a multiplier has no effect.
    m=max_by_class(p)
    s=p@P2C
    ratio=np.divide(s,m,out=np.ones_like(s),where=m>0)
    assert np.all(ratio>=1-1e-10) and np.all(ratio<=SIZE+1e-10)
    return ratio.mean(0)

def decisions(p,r,t):
    m=max_by_class(p)
    s=p@P2C
    out={"max":m,"sum":s,"mean":s/SIZE,"size":m*SIZE,
         "constant":m*r,"temperature":np.power(p,1/t)@P2C}
    assert np.all(out["max"].argmax(1)==PARENT[p.argmax(1)])
    assert not ((out["max"].argmax(1)!=0)&(s.argmax(1)==0)).any()
    return out

def solve(root,model,seed):
    # One checkpoint chosen by nine-way F1 on that fold's inner validation data only.
    x,info,epoch,_=snapshot(root,model,seed,"fine","val")
    data=get_meta(root,f"{model}_s{seed}","val")
    assert x.uid.equals(data.uid)
    y=numeric(data.gold,CLARITY)
    p=info["fine"]
    r=bias(p)
    grid={t:score(y,(np.power(p,1/t)@P2C).argmax(1))["macro_f1"] for t in TEMPS}
    t=max(TEMPS,key=grid.get)
    record=dict(model=model,seed=seed,epoch=epoch,n_validation=len(y),t=t,
                **{f"val_T{temp:g}":grid[temp] for temp in TEMPS},
                **{f"r{k}":r[k] for k in range(3)})
    z,info,ep,_=snapshot(root,model,seed,"fine","test")
    assert ep==epoch
    out=decisions(info["fine"],r,t)
    if "direct" in info:
        out["direct"]=info["direct"]
    assert np.all(info["hard"].argmax(1)==out["max"].argmax(1))
    assert_close(info["marginal"],out["sum"])
    return z.uid,out,record

def run(root,partial=False):
    root=Path(root)
    dest=root/"diagnostics"/"readouts"
    dest.mkdir(exist_ok=True,parents=True)
    entries=[]
    comparisons=[]
    params=[]
    count=0
    for condition in ("dual","fine","hier","clean_dual","matched_dual","fold_dual","fold_hier"):
        fold=condition.startswith("fold_")
        m=read(root/("checks/qe_pool_metadata.csv" if fold else "checks/qe_test_metadata.csv"))
        y=numeric(m.gold,CLARITY)
        parts=[condition.replace("fold_",f"fold{i}_") for i in range(5)] if fold else [condition]
        seeds=[42] if fold else SEEDS
        if partial and not all((root/f"study/{prefix}_s{s}/run.json").exists() for prefix in parts for s in seeds):
            continue
        allpred={}
        for seed in seeds:
            pred={}
            selection=[]
            for i,prefix in enumerate(parts):
                uid,output,record=solve(root,prefix,seed)
                params.append(record)
                selection.append(record["t"])
                use=m.fold.eq(i).to_numpy() if fold else np.ones(len(y),bool)
                assert list(uid)==list(m.uid[use])
                for dec,z in output.items():
                    panel=pred.setdefault(dec,np.full((len(m),3),np.nan))
                    assert np.isnan(panel[use]).all()
                    panel[use]=z/z.sum(1,keepdims=True)
            frame=m[["uid","gold"]].copy()
            for dec,pp in pred.items():
                assert np.allclose(pp.sum(axis=1),1.,atol=1e-8) and np.isfinite(pp).all()
                yp=pp.argmax(1)
                allpred.setdefault(dec,[]).append(yp)
                frame[f"choice_{dec}"]=np.asarray(CLARITY)[yp]
                for k in range(3):
                    frame[f"normalized_score_{dec}_{k}"]=pp[:,k]
                entries.append(dict(setting=condition,decoder=dec,n=len(m),seed=seed,
                                    calls_reply=int((yp==0).sum()),calls_nonreply=int((yp==2).sum()),
                                    **score(y,yp)))
            frame.to_csv(dest/f"{condition}_s{seed}.csv",index=False,float_format="%.16g")
            count+=1
        for left,right in [("sum","max"),("sum","constant"),("sum","size"),("sum","mean"),
                           ("temperature","sum"),("sum","direct")]:
            if left not in allpred or right not in allpred: continue
            comparisons.append(dict(setting=condition,a=left,b=right,
                                    **compare(y,allpred[left],allpred[right],m.interview,3)))
    values=[*cols(3),"calls_reply","calls_nonreply"]
    stats=save_panel(root,"readouts",entries,["setting","decoder","n"],values)
    pd.DataFrame(params).to_csv(root/"tables/readout_parameters.csv",index=False)
    pd.DataFrame(comparisons).to_csv(root/"tables/readout_comparisons.csv",index=False)
    print("Grouping mechanism:",count,"saved prediction sets;",len(params),"validation fits")
    return stats

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    run(a.root,a.partial)
