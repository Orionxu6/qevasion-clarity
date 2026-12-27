"""A paired seven-fold design. The row-stratified arm is a paper diagnostic only."""
import argparse
from pathlib import Path
import hashlib
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from src.data import load_split
from src.common import CLARITY,EVASION,C2I,E2I,RESULTS,log,save_json
from src.tfidf import make_pipe
from .linear import view
from .splits import key

HOME=Path(RESULTS)/"seven"
ARMS=("row","group")
VIEWS=("qa","question","answer")
FOLDS=range(1,8)
FIELDS=["uid","fold","interview","same_source","same_response","same_pair","shared_long"]
# The original study's non-alphabetic head order. Convert back before saving.
HEAD=["Declining to answer","Dodging","General","Explicit","Claims ignorance",
      "Clarification","Implicit","Partial/half-answer","Deflection"]
ORDER=[HEAD.index(e) for e in EVASION]

def encode_rows(d):
    return d.clarity_gold.map(C2I).to_numpy(),d.evasion_gold.map(E2I).to_numpy()

def frame(d,probabilities):
    labs=(CLARITY,EVASION)
    x=d[["uid"]].copy().reset_index(drop=True)
    for i,p in enumerate(probabilities):
        kind=("clarity","evasion")[i]
        assert np.all(np.isfinite(p)) and np.allclose(p.sum(1),1,rtol=2e-6)
        x["gold_"+kind]=d[kind+"_gold"].values
        x["pred_"+kind]=np.asarray(labs[i])[p.argmax(1)]
        for j,lab in enumerate(labs[i]):
            x["p_"+lab]=p[:,j]
    return x

def membership(d,arm):
    assert len(d)==3448 and arm in ARMS and d.uid.is_unique
    settings=dict(n_splits=7,shuffle=True,random_state=42)
    if arm=="row":
        assignments=StratifiedKFold(**settings).split(d,d.label)
    else:
        assignments=StratifiedGroupKFold(**settings).split(d,d.label,d.group)
    qa=pd.MultiIndex.from_arrays([d.text_a.map(key),d.text_b.map(key)])
    resp=d.text_b.map(key)
    url=pd.factorize(d.group,sort=False)[0]
    rows=[]
    for j,(a,b) in enumerate(assignments,1):
        same=resp.iloc[b].isin(resp.iloc[a]).values
        rows.append(pd.DataFrame(dict(uid=d.uid.values[b],fold=j,interview=url[b],
                     same_source=np.isin(url[b],url[a]),same_response=same,same_pair=qa[b].isin(qa[a]),
                     shared_long=same & resp.iloc[b].str.split().str.len().gt(5).values),index=b))
    q=pd.concat(rows).sort_index()
    assert q.index.equals(d.index) and q.uid.equals(d.uid)
    assert q.groupby("fold").size().between(470,515).all()
    assert q.iloc[:,3:].sum(axis=0).tolist()==([3422,2192,142,2049] if arm=="row" else [0,83,0,0])
    return q[FIELDS]

def ids(mat,fold):
    assert fold in FOLDS
    a,b=np.where(mat.fold!=fold)[0],np.where(mat.fold==fold)[0]
    assert len(a)+len(b)==3448 and not set(a)&set(b)
    return a,b

def fingerprint(df):
    return hashlib.sha256(df.to_csv(index=False,lineterminator="\n").encode()).hexdigest()

def main():
    t=time.time()
    d=load_split("qe_pool")
    y,_=encode_rows(d)
    stats=[]
    fingerprints={}
    for arm in ARMS:
        mat=membership(d,arm)
        folder=HOME/arm
        folder.mkdir(exist_ok=True,parents=True)
        target=folder/"design.csv"
        if target.exists():
            pd.testing.assert_frame_equal(pd.read_csv(target),mat)
        mat.to_csv(target,index=False)
        fingerprints[arm]=fingerprint(mat)
        for k in FOLDS:
            a,b=ids(mat,k)
            summary={c:int(mat[c].iloc[b].sum()) for c in FIELDS[3:]}
            stats.append({"arm":arm,"fold":k,"train":len(a),"val":len(b),
                          "val_groups":int(mat.interview.iloc[b].nunique()),**summary})
            loc=folder/f"fold{k}"
            loc.mkdir(exist_ok=True)
            for how in VIEWS:
                path=loc/f"lr_{how}.csv"
                pipe=make_pipe((1,2),"balanced",1.0,42+k)
                pipe.fit(view(d.iloc[a],how),y[a])
                assert list(pipe.classes_)==[0,1,2]
                prob=pipe.predict_proba(view(d.iloc[b],how))
                frame(d.iloc[b],[prob]).to_csv(path,index=False)
            log(f"seven split {arm} fold {k}: {len(a)}/{len(b)}; shared replies {summary['same_response']}")
    pd.DataFrame(stats).to_csv(HOME/"fold_sizes.csv",index=False)
    save_json({"fingerprints":fingerprints,"lr_files":len(stats)*3,"seconds":time.time()-t},HOME/"design.json")

if __name__=="__main__":
    main()
