"""Exploratory natural-pair diagnostics. These are never used to fit or select a model."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from src.common import CLARITY, RESULTS
from .audit import read, numeric, probs
from .choice import PRIMARY, SCALE, SEEDS
from .results import save_panel, snapshot
from .stats import mean_difference, _resample, B, BOOT_SEED
from .probe_results import group_names

def get_oof(root,m,partial=False):
    out={}
    for how in ("question","answer","qa"):
        x=pd.concat([read(root/f"linear/fold{j}_lr_{how}/test.csv") for j in range(5)])
        assert x.uid.is_unique and set(m.uid)==set(x.uid)
        x=x.set_index("uid").loc[m.uid]
        assert x.gold.tolist()==m.gold.tolist()
        out["lr_"+how]=probs(x,CLARITY)[None,:,:]
    for v in ("single_direct","dual_direct","dual_marginal","hier_marginal",
              "first_direct","chunk_direct","repeat_direct",
              "p0_single_direct","p1_single_direct","p2_single_direct"):
        f=root/f"ensembles/oof/{v}.csv"
        if partial and not f.exists(): continue
        x=read(f)
        assert x.uid.equals(m.uid) and x.gold.equals(m.gold) and x.fold.equals(m.fold)
        out[v]=probs(x,CLARITY)[None,:,:]
    return out

def original(root,m,choices,partial):
    pp={}
    for how in ("question","answer","qa"):
        x=read(root/f"linear/qe_{how}/test.csv")
        assert x.uid.equals(m.uid) and x.gold.equals(m.gold)
        pp["lr_"+how]=probs(x,CLARITY)[None,:,:]
    all_models=[*PRIMARY,("answer","direct"),*((f"p{i}_single","direct") for i in range(3))]
    for mod,key in all_models:
        if partial and any(not (root/f"study/{mod}_s{s}/run.json").exists() for s in SEEDS):continue
        ps=[]
        for s in SEEDS:
            x,p,_,_=snapshot(root,mod,s,key)
            assert x.uid.equals(m.uid)
            ps.append(p[key])
        pp[mod+"_"+key]=np.asarray(ps)
    for fam,c in choices.items():
        selected=pp[c["winner"]+"_"+c["key"]]
        pp[fam+"_ensemble"]=selected.mean(axis=0,keepdims=True)
        pp[fam+"_representative"]=selected[[SEEDS.index(c["representative"])]]
    return pp

def equal_prefix(root,meta,pr,choices):
    pp={}
    uids=list(dict.fromkeys([*pr.a,*pr.b]))
    idx=meta.set_index("uid",drop=False).loc[uids].reset_index(drop=True)
    for name,ids in group_names(choices):
        ps=[]
        for f in ([ids] if isinstance(ids,str) else ids):
            x=read(root/f"diagnostics/natural/{f}.csv")
            assert x.uid.is_unique
            x=x.set_index("uid").loc[uids]
            assert x.gold.tolist()==idx.gold.tolist()
            assert x.groupby([idx.interview.values,idx.answer.values]).words.nunique().max()==1
            ps.append(probs(x,CLARITY))
        pp[name]=np.asarray(ps)
        if name.endswith("_ensemble"):
            pp[name]=pp[name].mean(axis=0,keepdims=True)
    return pp,idx

def blocks(mm,pr):
    ok=mm.groupby(["interview","pair"]).gold.transform("nunique").eq(1)
    uncut=ok & mm.pair_len.le(512)
    masks={"all":np.ones(len(mm),bool),"clean":ok,"uncut":uncut,
           "uncut_unseen":uncut&~mm.answer_seen_in_fold}
    for k,mask in masks.items():
        good=set(mm.uid[mask])
        q=pr[pr.a.isin(good)&pr.b.isin(good)].copy().reset_index(drop=True)
        assert int((~q.same).sum())=={"all":804,"clean":724,"uncut":409,"uncut_unseen":399}[k]
        yield k,q

def difference_gap(first,second,is_diff,interview):
    """(flip on different - flip on same) model A minus B; same interviews in both strata."""
    x=first.mean(0)-second.mean(0)
    keys,g=np.unique(interview,return_inverse=True)
    def counts(w): return np.bincount(g,weights=w,minlength=len(keys))
    data=np.column_stack([counts(x*is_diff),counts(is_diff),counts(x*~is_diff),counts(~is_diff)])
    def extract(p):
        keep=(p[:,1]>0)&(p[:,3]>0)
        return p[keep,0]/p[keep,1]-p[keep,2]/p[keep,3]
    v=np.concatenate([extract(z) for z in _resample(data,B,BOOT_SEED)])
    lo,hi=np.quantile(v,[.025,.975])
    return dict(delta=extract(data.sum(0,keepdims=True))[0],lo=lo,hi=hi,draws=len(v),
                groups=len(keys),n=len(g),rng=BOOT_SEED)

def evaluate(m,p,panel,source,block,rows,contrasts):
    lookup=pd.Index(m.uid)
    a,b=lookup.get_indexer(p.a),lookup.get_indexer(p.b)
    assert min(a.min(),b.min())>=0 and m.uid.is_unique
    assert (m.interview.values[a]==m.interview.values[b]).all()
    assert (m.answer.values[a]==m.answer.values[b]).all()
    assert (m.question.values[a]!=m.question.values[b]).all()
    if source=="oof": assert (m.fold.values[a]==m.fold.values[b]).all()
    y=numeric(m.gold,CLARITY)
    diff=y[a]!=y[b]
    assert np.all(diff==~p.same.to_numpy())
    groups=p.interview.to_numpy()
    meta=dict(source=source,block=block)
    cache={}
    def within_answer(z,mask):
        # Give each distinct answer text the same weight. Text codes are assigned in metadata.py.
        return pd.Series(z[mask]).groupby(p.answer.to_numpy()[mask]).mean().mean()
    for name,x in panel.items():
        assert x.shape[1:]==(len(m),3) and np.allclose(x.sum(2),1,rtol=2e-6)
        pred=x.argmax(2)
        flip=pred[:,a]!=pred[:,b]
        both=(pred[:,a]==y[a])&(pred[:,b]==y[b])
        # Do not silently overwrite raw FP16 inferences. In the original batch ordering
        # identical answer-only inputs can have tiny numerical differences. Use the
        # deduplicated equal_prefix block to interpret ranks for this negative control.
        # Compare the products directly to avoid log(0) and preserve exact ties.
        good=x[:,a,y[a]]*x[:,b,y[b]]
        swap=x[:,a,y[b]]*x[:,b,y[a]]
        win=good>swap
        tie=good==swap
        assert not np.any(win[:,~diff]) and np.all(tie[:,~diff])
        if name in ("lr_answer","answer_direct") and (name=="lr_answer" or block=="equal_prefix"):
            assert not flip.any() and tie.all()
        cache[name]=dict(win=win,flip=flip,both=both)
        contrast=difference_gap(flip,np.zeros_like(flip),diff,groups)
        contrasts.append(dict(**meta,metric="flip_gap",a=name,b="zero",**contrast))
        for j in range(len(x)):
            pair=dict(**meta,name=name,seed=SEEDS[j] if len(x)==3 else ("42" if source=="oof" else "fixed"),
                      paired_max_change=float(np.abs(x[j,a]-x[j,b]).max()),
                      paired_mean_change=float(np.abs(x[j,a]-x[j,b]).max(1).mean()),
                      win_n=win[j,diff].sum(),tie_n=tie[j,diff].sum(),loss_n=(good[j,diff]<swap[j,diff]).sum(),
                      win=win[j,diff].mean(),tie=tie[j,diff].mean(),loss=(good[j,diff]<swap[j,diff]).mean(),
                      gap=flip[j,diff].mean()-flip[j,~diff].mean())
            for lab,mask in [("diff",diff),("same",~diff)]:
                q=p[mask]
                pair[lab+"_pairs"]=len(q)
                pair[lab+"_answers"]=q.answer.nunique()
                pair[lab+"_interviews"]=q.interview.nunique()
                for fn,arr in (("flip",flip[j]),("both",both[j])):
                    pair[lab+"_"+fn+"_n"]=arr[mask].sum()
                    pair[lab+"_"+fn]=arr[mask].mean()
                    pair[lab+"_"+fn+"_balanced"]=within_answer(arr,mask)
            rows.append(pair)
    tests=[("p2_single_direct",b) for b in ("p0_single_direct","p1_single_direct","single_direct","lr_question")]
    tests += [("p1_single_direct","p0_single_direct"),("single_direct","lr_question"),("dual_direct","single_direct"),
              ("main_ensemble","lr_question")]
    for left,right in tests:
        if left not in cache or right not in cache:continue
        u,v=cache[left],cache[right]
        for metric,key,mask in [("rank_win","win",diff),("diff_both","both",diff),("diff_flip","flip",diff),
                                ("same_flip","flip",~diff),("same_both","both",~diff)]:
            contrasts.append(dict(**meta,metric=metric,a=left,b=right,**mean_difference(
                                  u[key][:,mask],v[key][:,mask],groups[mask])))
        contrasts.append(dict(**meta,metric="flip_gap",a=left,b=right,
                              **difference_gap(u["flip"],v["flip"],diff,groups)))

def run(root,choices,partial=False):
    root=Path(root)
    rows=[]
    tests=[]
    m=read(root/"checks/qe_pool_metadata.csv")
    p=read(root/"checks/qe_pool_pairs.csv")
    panel=get_oof(root,m,partial)
    for block,pr in blocks(m,p):
        evaluate(m,pr,panel,"oof",block,rows,tests)
    m=read(root/"checks/qe_test_metadata.csv")
    p=read(root/"checks/qe_test_pairs.csv")
    panel=original(root,m,choices,partial)
    evaluate(m,p,panel,"test","original",rows,tests)
    if not partial:
        eq,idx=equal_prefix(root,m,p,choices)
        evaluate(idx,p,eq,"test","equal_prefix",rows,tests)
    keys=["source","block","name",*[s+"_"+k for s in ("diff","same") for k in ("pairs","answers","interviews")]]
    values=[k for k in rows[0] if k not in keys+["seed"]]
    df=save_panel(root,"assignment",rows,keys,values)
    pd.DataFrame(tests).to_csv(root/"tables/assignment_comparisons.csv",index=False)
    return df

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    from .choice import select
    choices={} if a.partial else {k:select(a.root,k) for k in ("main",)}
    x=run(a.root,choices,a.partial)
    print(x.query("block=='uncut'")[["name","diff_pairs","diff_both","same_flip","win","tie","loss"]].round(4).to_string(index=False))
