"""Paired five-fold windows and a target-independent comparison of three ensemble rules."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.common import CLARITY,RESULTS,metrics,log,save_json
from .fold_external import MEMBERS,which
from .audit import read,js,probs,numeric,assert_close
from .stats import compare
from .results import score

def contrast(x,y,g,v,w,**meta):
    q=v[x].argmax(1)
    r=w[x].argmax(1)
    t=y[x]
    same=q==r
    up=int(((q==t)&(r!=t)).sum())
    down=int(((q!=t)&(r==t)).sum())
    miss=int(((q!=t)&(r!=t)&~same).sum())
    good=int(((q==t)&(r==t)).sum())
    bad=int(((q!=t)&(r!=t)&same).sum())
    assert up+down+miss+good+bad==len(q)
    return dict(**meta,corrected=up,lost=down,changed_wrong=miss,both_correct=good,both_wrong_same=bad,
                **compare(t,q,r,g[x],3))

def cm_parts(y,p):
    v=p.argmax(1)
    cm=np.bincount(3*y+v,minlength=9).reshape(3,3)
    brier=np.square(p-np.eye(3)[y]).sum(1).mean()
    return dict(n=len(y),brier=brier,**score(y,v),
             **{f"cm{i}{j}":int(cm[i,j]) for i in range(3) for j in range(3)})

def paths(root):
    m=read(root/"checks/qe_pool_metadata.csv")
    a=[]
    for name in MEMBERS:
        _,mode,rule=which(name,0)
        k=name+"_"+rule
        df=read(root/f"ensembles/oof/{k}.csv")
        assert df.uid.equals(m.uid) and df.fold.equals(m.fold) and df.gold.equals(m.gold)
        a.append(probs(df,CLARITY))
    return m,np.stack(a,1)

def oof_windows(root,m,train):
    y=numeric(m.gold,CLARITY)
    g=m.interview.values
    many=m.n_chunks.values>1
    assert np.bincount(y[many]).tolist()==[271,683,35]
    blocks=dict(all=np.ones(len(m),bool),multi=many,one=~many,multi_complete=many&~m.chunk_cut.values)
    rows=[]
    tests=[]
    for key,x in blocks.items():
        q={name:train[:,MEMBERS.index(name)] for name in ["first","chunk","repeat"]}
        for k,p in q.items():
            rows.append(dict(block=key,model=k,groups=len(set(g[x])),**cm_parts(y[x],p[x])))
        for a,b in [("chunk","first"),("repeat","chunk"),("repeat","first")]:
            tests.append(contrast(x,y,g,q[a],q[b],block=key,a=a,b=b))
    pd.DataFrame(rows).to_csv(root/"tables/oof_windows.csv",index=False)
    pd.DataFrame(tests).to_csv(root/"tables/oof_window_comparisons.csv",index=False)

def fit_stack(train,y):
    z=train.reshape(len(train),-1)
    models={}
    for k,c in [("stack",None),("balanced","balanced")]:
        m=LogisticRegression(C=1.,class_weight=c,random_state=42,max_iter=3000).fit(z,y)
        assert m.classes_.tolist()==[0,1,2] and m.n_iter_.max()<3000
        models[k]=m
    return models

def external(root,t):
    arr=[]
    info=[]
    for i in range(5):
        fold=[]
        for name in MEMBERS:
            tag,mode,rule=which(name,i)
            tag+="_s42"
            path=root/f"fold_external/{tag}.csv"
            df=read(path)
            r=js(path.with_suffix(".json"))
            src=js(root/f"study/{tag}/run.json")
            assert src["chosen"][rule]==r["epoch"] and src["seed"]==r["seed"]==42
            assert r["tag"]==tag and r["fold"]==i and r["mode"]==name and r["rule"]==rule
            assert r["replay_max_error"]<=1e-6 and r["test_rows"]==len(df)==308
            assert src["sizes"]["test"]==r["outer_rows"]
            assert t.uid.equals(df.id) and df.id.is_unique
            assert set(df.columns)=={"id","prediction",*["p_"+c for c in CLARITY]}
            p=probs(df,CLARITY)
            assert np.array_equal(numeric(df.prediction,CLARITY),p.argmax(1))
            info.append(r)
            fold.append(p)
        arr.append(np.stack(fold,1))
    pd.DataFrame(info).to_csv(root/"tables/fold_inference.csv",index=False)
    return np.stack(arr,0),info

def signals(models,ext):
    out={k:ext[:,:,j].mean(0) for j,k in enumerate(MEMBERS)}
    out["equal"]=ext.mean((0,2))
    for name,model in models.items():
        qs=[]
        for x in ext:
            p=model.predict_proba(x.reshape(len(x),-1))
            qs.append(p)
        out[name]=np.mean(qs,0)
    for k,v in out.items():
        assert v.shape==(308,3) and np.isfinite(v).all() and (v>=0).all()
        assert np.max(abs(v.sum(1)-1))<2e-6
    return out

def report(root,t,panel,save_predictions=True):
    meta=[]
    records=[]
    comparisons=[]
    y=numeric(t.gold,CLARITY)
    g=t.interview.values
    unseen=~(t.fit_interview|t.val_interview).values
    assert unseen.sum()==190
    for name,p in panel.items():
        records.append(pd.DataFrame(dict(id=t.uid,gold=t.gold,prediction=np.asarray(CLARITY)[p.argmax(1)],
                       probability=[json.dumps(x.tolist(),separators=(",",":")) for x in p],model=name,
                       **{"p_"+lab:p[:,i] for i,lab in enumerate(CLARITY)})))
    folder=root/"fold_external"
    targets=folder/"predictions.csv"
    if save_predictions:
        pd.concat(records,ignore_index=True).to_csv(targets,index=False,float_format="%.17g")
    df=pd.read_csv(targets,float_precision="round_trip")
    assert len(df)==len(t)*len(panel)
    for name,p in panel.items():
        z=df.loc[df.model==name]
        assert z.id.tolist()==t.uid.tolist() and z.gold.tolist()==t.gold.tolist()
        assert np.array_equal(numeric(z.prediction,CLARITY),p.argmax(1))
        assert_close(probs(z,CLARITY),p)
        assert_close(np.asarray(z.probability.map(json.loads).tolist()),p)
    save_json({k:metrics(y,p.argmax(1),CLARITY) for k,p in panel.items()},folder/"metrics.json")
    for block,mask in [("all",np.ones(len(t),bool)),("unseen",unseen)]:
        for k,p in panel.items():
            meta.append(dict(model=k,block=block,groups=len(set(g[mask])),**cm_parts(y[mask],p[mask])))
        for a,b in [("balanced","equal"),("stack","equal"),("balanced","stack"),("balanced","first"),
                    ("equal","first"),("stack","first"),("chunk","first"),("repeat","chunk")]:
            comparisons.append(contrast(mask,y,g,panel[a],panel[b],block=block,a=a,b=b))
    pd.DataFrame(meta).to_csv(root/"tables/combined.csv",index=False)
    pd.DataFrame(comparisons).to_csv(root/"tables/combined_comparisons.csv",index=False)

def from_archive(root):
    """Recheck archived stacking decisions without fitting or loading a model."""
    root=Path(root)
    m,a=paths(root)
    oof_windows(root,m,a)
    t=read(root/"checks/qe_test_metadata.csv")
    ext,info=external(root,t[["uid"]])
    panel=signals({},ext)
    saved=read(root/"fold_external/predictions.csv")
    assert len(info)==35 and len(saved)==10*len(t)
    for key in [*panel,"stack","balanced"]:
        x=saved.loc[saved.model==key]
        p=probs(x,CLARITY)
        assert x.id.tolist()==t.uid.tolist() and x.gold.tolist()==t.gold.tolist()
        assert np.array_equal(numeric(x.prediction,CLARITY),p.argmax(1))
        assert_close(np.stack(x.probability.map(json.loads)),p)
        if key in panel:assert_close(panel[key],p)
        else:panel[key]=p
    report(root,t,panel,save_predictions=False)

def run(root):
    root=Path(root)
    m,a=paths(root)
    oof_windows(root,m,a)
    models=fit_stack(a,numeric(m.gold,CLARITY))
    t=read(root/"checks/qe_test_metadata.csv")
    ext,info=external(root,t[["uid"]])
    panel=signals(models,ext)
    report(root,t,panel)
    # Do not export fitted model parameters. Only count rows, settings, predictions and checks.
    save_json(dict(members=list(MEMBERS),rows=len(m),systems=len(panel),meta_models=len(models),
                   generalization_rows=len(t),fold_passes=len(info),max_outer_err=max(r["replay_max_error"] for r in info)),
              root/"checks/combined.json")
    log(f"Verified {len(info)} fold readouts, {len(panel)} external systems and 2 out-of-fold meta-models")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    run(p.parse_args().root)
