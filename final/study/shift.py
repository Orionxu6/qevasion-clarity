"""Accounting for target validation-test changes with fixed decisions.

This is descriptive. Swapping a class mix or a conditional error rate does
not identify the data collection mechanism that produced the change.
"""
import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
from src.common import WGM_LABELS, RESULTS
from .choice import SEEDS
from .audit import read, numeric, probs, assert_close
from .results import save_panel

LEVELS = ("all","ordinary","adversarial")
FACTORS = ("prior","fpr","fnr")
NAMES = [f"w{n}_{k}" for n in (10,30,100) for k in ("qa","answer","base","warm")]

def value(rates):
    p,u,v = rates
    c,d = (1-p)*(1-u),p*(1-v)
    err = (1-p)*u+p*v
    return c/(2*c+err)+d/(2*d+err)

def attribute(start,end):
    """Mean finite changes over every replacement order."""
    delta = np.zeros(3)
    for order in permutations(range(3)):
        r = list(start)
        for k in order:
            before = value(r)
            r[k] = end[k]
            delta[k] += value(r)-before
    delta /= 6
    assert_close(delta.sum(),value(end)-value(start))
    return dict(gap=value(end)-value(start),
                mix_only_f1=value([end[0],*start[1:]]),
                **{"part_"+k:v for k,v in zip(FACTORS,delta)})

def prepare(root):
    pool=read(root/"checks/wgm_pool_metadata.csv")
    groups=read(root/"checks/wgm_membership.csv")
    assert pool.uid.equals(groups.uid)
    held=groups.s13_p10.eq("val")
    assert groups.iloc[:,1:].eq("val").eq(held,axis="rows").all().all()
    val=pool.loc[held].reset_index(drop=True)
    test=read(root/"checks/wgm_test_metadata.csv")
    assert len(val)==3787 and val.prompt.nunique()==1863
    assert len(test)==test.prompt.nunique()==1720
    assert not set(val.prompt)&set(pool.loc[~held,"prompt"])
    a=val.assign(y=numeric(val.gold,WGM_LABELS)).groupby("prompt").y.agg(["size","sum"])
    targets=a.index[(a["size"]==2)&(a["sum"]==1)]
    paired=val[val.prompt.isin(targets)]
    pos,neg=(paired.index[paired.gold.eq(k)].to_numpy() for k in WGM_LABELS[::-1])
    def sorted_ids(idx):
        return idx[np.argsort(val.prompt.values[idx])]
    pos,neg=sorted_ids(pos),sorted_ids(neg)
    assert len(pos)==len(neg)==1819
    assert np.array_equal(val.prompt.values[pos],val.prompt.values[neg])
    return {"val":val,"test":test},pos,neg

def decode(root,name,seed,part,epoch,meta):
    folder=root/("linear" if epoch==0 else "study")/f"{name}_s{seed}"
    file=folder/(f"ep{epoch}_{part}.csv" if epoch else f"{part}.csv")
    f=read(file)
    suffix="_refusal" if epoch else ""
    assert f.uid.equals(meta.uid) and f["gold"+suffix].equals(meta.gold)
    p=probs(f,WGM_LABELS,"p"+suffix+"_")
    pred=numeric(f["pred"+suffix],WGM_LABELS)
    assert np.array_equal(p.argmax(1),pred)
    adv=meta.adversarial.astype(str).str.lower().map(
        {"false":False,"true":True,"0":False,"1":True,"0.0":False,"1.0":True})
    assert adv.notna().all() and adv.nunique()==2
    by_key={}
    for block,mask in [("all",np.ones(len(meta),bool)),("ordinary",~adv.values),("adversarial",adv.values)]:
        y=numeric(meta.gold,WGM_LABELS)
        a,b,c,d=np.bincount(y[mask]*2+pred[mask],minlength=4).tolist()
        assert a+b>0 and c+d>0
        prior=(c+d)/sum((a,b,c,d))
        r=[prior,b/(a+b),c/(c+d)]
        assert_close(value(r),a/(2*a+b+c)+d/(2*d+b+c))
        by_key[block]=dict(tn=a,fp=b,fn=c,tp=d,prior=prior,fpr=r[1],fnr=r[2],macro_f1=value(r))
    return by_key,pred,p[:,1]

def length_check(meta,decisions,key):
    """Conditional rates at common exact lengths, plus a bound for missing lengths only."""
    out=[]
    for g,measure in enumerate(("fpr","fnr")):
        hist=[]
        size=1+max(int(v.a_words.max()) for v in meta.values())
        for part,pred in zip(("val","test"),decisions):
            m=meta[part]
            target=numeric(m.gold,WGM_LABELS)==g
            nword=m.a_words.values.astype(int)
            assert np.array_equal(m.a_words.values,nword) and nword.min()>=0
            freq=np.bincount(nword[target],minlength=size)
            errors=np.bincount(nword[target&(pred!=g)],minlength=size)
            rate=np.divide(errors,freq,out=np.zeros(size),where=freq>0)
            hist.append((freq,errors,rate))
        (a,h,u),(b,j,v)=hist
        seen=(a>0)&(b>0)
        freq=np.minimum(a,b)
        counts=(int(a.sum()),int(b.sum()),int(a[seen].sum()),int(b[seen].sum()),int(freq.sum()),int(seen.sum()))
        assert counts==[(1891,1157,1428,1079,898,475),(1896,563,1419,545,520,219)][g]
        lo=float(b@u/b.sum())
        hi=float(lo+b[~seen].sum()/b.sum())
        vm,tm=float(freq@u/freq.sum()),float(freq@v/freq.sum())
        actual=float(j.sum()/b.sum())
        assert abs(lo-b[seen]@u[seen]/b.sum())<1e-12 and hi<=1.000000001
        out.append(dict(**key,metric=measure,n_val=counts[0],n_test=counts[1],covered_val=counts[2],
            covered_test=counts[3],mass=counts[4],lengths=counts[5],val_err=h.sum(),test_err=j.sum(),
            val_rate=h.sum()/a.sum(),test_rate=actual,observed_val_errors_at_test_mix=lo*b.sum(),
            lower=lo,upper=hi,matched_val=vm,matched_test=tm,matched_difference=tm-vm,
            test_minus_upper=actual-hi,matched_val_errors=vm*freq.sum(),matched_test_errors=tm*freq.sum()))
    return out

def run(root,partial=False):
    root=Path(root)
    meta,pos,neg=prepare(root)
    raw=read(root/"tables/wgm_runs.csv")
    rows,pairs,strata=[],[],[]
    for name in NAMES:
        runs=raw[(raw.name==name)&(raw.block=="all")]
        if partial and len(runs)!=3:continue
        assert len(runs)==3 and list(runs.seed.astype(int))==list(SEEDS)
        for r in runs.itertuples():
            seed=int(r.seed)
            epoch=int(r.selected)
            key=dict(name=name,seed=seed,epoch=epoch)
            x,pred,prob=decode(root,name,seed,"val",epoch,meta["val"])
            y,yp,_=decode(root,name,seed,"test",epoch,meta["test"])
            strata.extend(length_check(meta,(pred,yp),key))
            assert_close(x["all"]["macro_f1"],r.val_f1)
            assert_close(y["all"]["macro_f1"],r.macro_f1)
            exact=np.bincount(2*pred[pos]+pred[neg],minlength=4)
            wins=(prob[pos]>prob[neg]).sum()
            ties=(prob[pos]==prob[neg]).sum()
            pairs.append(dict(**key,n=len(pos),both_negative=exact[0],reversed_calls=exact[1],
                         correct=exact[2],both_positive=exact[3],higher=wins,ties=ties,
                         both_ok=exact[2]/len(pos),rank=(wins+0.5*ties)/len(pos)))
            for block in LEVELS:
                parts=attribute([x[block][v] for v in FACTORS],[y[block][v] for v in FACTORS])
                row=dict(**key,block=block,**parts)
                for part,res in (("val",x),("test",y)):
                    row.update({part+"_"+k:v for k,v in res[block].items()})
                rows.append(row)
    assert partial or (len(rows)==108 and len(pairs)==36)
    rates=[p+"_"+key for p in ("val","test") for key in (*FACTORS,"macro_f1")]
    rates+=["gap","mix_only_f1"]+["part_"+k for k in FACTORS]
    save_panel(root,"target_shift",rows,["name","block"],rates)
    save_panel(root,"target_pairs",pairs,["name","n"],["both_ok","rank"])
    save_panel(root,"target_by_length",strata,
        ["name","metric","n_val","n_test","covered_val","covered_test","mass","lengths"],
        ["val_rate","test_rate","lower","upper","matched_val","matched_test","matched_difference","test_minus_upper"])
    print(f"Audited {len(pairs)} target fits on validation pairs and {len(rows)} decompositions.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    run(args.root,args.partial)
