"""Matched 16-token regions, two tasks. See notes/position.md before interpreting."""
from pathlib import Path
import argparse
import warnings
from itertools import product
import pandas as pd
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix
from src.common import RESULTS,CLARITY,WGM_LABELS,save_json
from src.tfidf import make_pipe
from .audit import numeric,read,probs,get_meta,js,digest
from .results import score,predictions
from .stats import compare

WIDTH=16
VIEWS=("begin","center","end","full")
TASKS={"qe":(CLARITY,"single_s42","interview"),"wgm":(WGM_LABELS,"w100_base_s42","prompt")}
PAIRS=(("begin","end"),("begin","center"),("full","begin"))

def regions(tokens):
    m=len(tokens)
    assert m>=3*WIDTH
    starts=[0,(m-WIDTH)//2,m-WIDTH]
    assert starts[1]>=WIDTH and starts[2]>=starts[1]+WIDTH
    return [tokens[k:k+WIDTH] for k in starts]+[tokens]

def folder(root):
    return Path(root)/"diagnostics"/"position"

def fit():
    from src.data import load_split
    from .splits import wgm_frames
    root=Path(RESULTS)
    dest=folder(root)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"complete.json").is_file():
        raise FileExistsError("A completed position experiment exists.")
    unit=make_pipe((1,1),"balanced",1.,42).named_steps["tfidf"].build_analyzer()
    params={"width":WIDTH,"min_words":3*WIDTH,"seed":42,"C":1.0,"models":{}}
    for task,(labs,tag,group) in TASKS.items():
        frames=([load_split("qevasion_"+x) for x in ("train","test")] if task=="qe"
                else wgm_frames(42,100)[::2])
        text={}
        meta={}
        for split,df in zip(("train","test"),frames):
            check=get_meta(root,tag,split)
            assert list(check.uid)==list(df.uid) and list(check.gold)==list(df.label)
            ts=[unit(x) for x in df.text_b]
            counts=check[["uid","gold"]].copy()
            counts["words"]=[len(t) for t in ts]
            counts.to_csv(dest/f"{task}_{split}.csv",index=False)
            keep=counts.words>=3*WIDTH
            meta[split]=check.loc[keep].reset_index(drop=True)
            blocks=[regions(t) for t in ts if len(t)>=3*WIDTH]
            text[split]={v:[" ".join(b[i]) for b in blocks] for i,v in enumerate(VIEWS)}
            assert len(blocks)==len(meta[split])
            print(task,split,len(blocks),meta[split].gold.value_counts().to_dict(),flush=True)
            for v in VIEWS[:-1]:
                assert all(len(s.split())==WIDTH for s in text[split][v])
        y=numeric(meta["train"].gold,labs)
        for v in VIEWS:
            model=make_pipe((1,2),"balanced",1.,42)
            # Tokenization and normalization already completed by the common unigram analyzer.
            tf=model.named_steps["tfidf"]
            tf.set_params(lowercase=False,strip_accents=None,tokenizer=str.split,token_pattern=None)
            with warnings.catch_warnings():
                warnings.simplefilter("error",ConvergenceWarning)
                model.fit(text["train"][v],y)
            lr=model.named_steps["lr"]
            assert np.array_equal(lr.classes_,np.arange(len(labs)))
            params["models"][task+"_"+v]={"fit":len(y),"vocab":len(tf.vocabulary_),
                "iterations":int(lr.n_iter_.max()),"test":len(meta["test"])}
            for t in VIEWS:
                x=tf.transform(text["test"][t])
                p=lr.predict_proba(x)
                assert np.array_equal(p.argmax(1),lr.predict(x))
                out=predictions(meta["test"],p,labs)
                out["active"]=x.getnnz(axis=1)
                out.to_csv(dest/f"{task}_{v}_{t}.csv",index=False)
            print(task,v,params["models"][task+"_"+v],flush=True)
    params["hashes"]={x.name:digest(x) for x in sorted(dest.glob("*.csv"))}
    assert len(params["hashes"])==36
    save_json(params,dest/"complete.json")



def four_way(y,groups,pred,k,seed=20261227,B=10000):
    """Bootstrap one interaction with the same cluster draws for all four settings."""
    # Number clusters by first appearance to make the singleton draw order the test order.
    codes,keys=pd.factorize(groups,sort=False)
    n=len(keys)
    values=[pred[b,b] for b in ("begin","end")]+[pred["full",b] for b in ("begin","end")]
    cells=np.stack([np.bincount(codes*k*k+y*k+p,minlength=n*k*k) for p in values],axis=1).reshape(n,-1)
    def calc(weights):
        z=(weights @ cells).reshape(-1,k,k,4)
        actual=z.sum(axis=2)
        predicted=z.sum(axis=1)
        tp=z[:,range(k),range(k),:]
        den=actual+predicted
        f=np.divide(2*tp,den,out=np.zeros_like(den,dtype=float),where=den>0).mean(axis=1)
        a=tp.sum(axis=1)/actual.sum(axis=1)
        direction=np.array([1.,-1.,-1.,1.])
        return np.column_stack([f@direction,a@direction])
    value=calc(np.ones((1,n)))[0]
    rng=np.random.default_rng(seed)
    draws=[]
    for start in range(0,B,200):
        m=min(200,B-start)
        samples=rng.integers(n,size=(m,n))
        bins=(samples+np.arange(m)[:,None]*n).ravel()
        weights=np.bincount(bins,minlength=m*n).reshape(m,n)
        draws.append(calc(weights.astype(float)))
    lo,hi=np.quantile(np.concatenate(draws),[.025,.975],axis=0)
    return dict(draws=B,rng=seed,n=len(y),groups=n,macro_delta=value[0],macro_lo=lo[0],macro_hi=hi[0],
                acc_delta=value[1],acc_lo=lo[1],acc_hi=hi[1])

def report(root):
    root=Path(root)
    dest=folder(root)
    doc=js(dest/"complete.json")
    assert doc["width"]==WIDTH and doc["min_words"]==3*WIDTH and doc["seed"]==42 and doc["C"]==1
    assert len(doc["models"])==8 and len(doc["hashes"])==36
    assert doc["hashes"]=={x.name:digest(x) for x in dest.glob("*.csv")}
    rows=[]
    changes=[]
    interactions=[]
    for task,(labs,tag,grp) in TASKS.items():
        meta={}
        for split in ("train","test"):
            check=get_meta(root,tag,split)
            u=read(dest/f"{task}_{split}.csv")
            assert list(u)==["uid","gold","words"] and list(check.uid)==list(u.uid)
            assert list(check.gold)==list(u.gold) and u.uid.is_unique
            assert u.words.ge(0).all() and (u.words==u.words.astype(int)).all()
            meta[split]=check.loc[u.words>=3*WIDTH].reset_index(drop=True)
        test=meta["test"]
        y=numeric(test.gold,labs)
        groups=test[grp].to_numpy()
        k=len(labs)
        pred={}
        for v,t in product(VIEWS,repeat=2):
            info=doc["models"][task+"_"+v]
            assert 0<info["iterations"]<3000 and 0<info["vocab"]<=100000
            assert len(test)==info["test"] and len(meta["train"])==info["fit"]
            f=read(dest/f"{task}_{v}_{t}.csv")
            assert list(f.uid)==list(test.uid) and f.gold.equals(test.gold)
            p=probs(f,labs,"p_")
            z=pred[v,t]=p.argmax(1)
            assert np.array_equal(z,numeric(f.pred,labs))
            assert f.active.between(0,info["vocab"] if t=="full" else 2*WIDTH-1).all()
            cm=confusion_matrix(y,z,labels=list(range(k)))
            rows.append(dict(task=task,trained=v,visible=t,groups=len(np.unique(groups)),**info,
                 zero=int(f.active.eq(0).sum()),active_mean=f.active.mean(),**score(y,z,labs),
                 **{f"m{i}{j}":int(cm[i,j]) for i,j in product(range(k),repeat=2)}))
        for mode in ("matched","fixed"):
            for a,b in PAIRS:
                u=pred[(a if mode=="matched" else "full"),a]
                v=pred[(b if mode=="matched" else "full"),b]
                changes.append(dict(task=task,mode=mode,a=a,b=b,switch=int(sum(u!=v)),
                    gain=int(sum((u==y)&(v!=y))),loss=int(sum((v==y)&(u!=y))),
                    **compare(y,u,v,groups,k)))
        interactions.append(dict(task=task,**four_way(y,groups,pred,k)))
    (root/"tables").mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(root/"tables/position.csv",index=False)
    pd.DataFrame(changes).to_csv(root/"tables/position_comparisons.csv",index=False)
    pd.DataFrame(interactions).to_csv(root/"tables/position_interaction.csv",index=False)
    print("Position: checked 8 fits, 32 evaluations, 12 paired differences")
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("fit","report"))
    cli.add_argument("--root",type=Path,default=Path(RESULTS))
    args=cli.parse_args()
    if args.action=="fit":
        assert args.root==Path(RESULTS)
        fit()
    report(args.root)
