"""Follow-up check with 308 untouched test rows and disjoint interview sources."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.common import RESULTS, C2I, E2I, CLARITY, metrics, save_json, log
from src.data import load_split
from .splits import key
from .choice import SEEDS

RES=Path(RESULTS)
ARMS=("clean","matched")
def modes(root):
    c=json.loads((root/"tables/choice_main.json").read_text())
    return list(dict.fromkeys(["single","dual",c["winner"]]))

def mask(df,others,field):
    return df[field].map(key).isin(set(pd.concat([m[field] for m in others]).map(key)))

def blocked(tr,va,te):
    # This function only needs source IDs and strings from the test split.
    val=va[~(mask(va,[te],"group")|mask(va,[te],"text_b"))]
    pool=tr[~mask(tr,[val,te],"text_b")]
    clean=pool[~mask(pool,[te],"group")]
    assert (len(val),len(pool),len(clean))==(488,2870,2315)
    for i,d in enumerate([clean,val]):
        for field in ("text_b","group"):
            assert not mask(d,[clean,val,te][i+1:],field).any()
    return val,pool,clean

def strata(df):
    return df.assign(bucket=pd.cut(df.text_b.str.split().str.len(),[-1,100,250,500,np.inf],labels=False))

def match(pool,clean,seed):
    rng=np.random.default_rng(seed)
    chosen=[]
    fields=["evasion_gold","bucket"]
    for _,s in strata(pool).groupby(fields):
        n=s.index.isin(clean.index).sum()
        chosen.extend(rng.choice(s.index.to_numpy(),n,replace=False).tolist())
    matched=pool.loc[sorted(chosen)]
    assert strata(matched).groupby(fields).size().equals(strata(clean).groupby(fields).size())
    assert len(matched)==len(clean) and matched.uid.is_unique
    return matched

def frames(arm,seed):
    tr,va,te=[load_split("qevasion_"+s) for s in ("train","val","test")]
    val,pool,clean=blocked(tr,va,te[["text_b","group"]])
    use=clean if arm=="clean" else match(pool,clean,seed)
    a,b,c=[d.reset_index(drop=True) for d in (use,val,te)]
    for d in [a,b,c]:
        d["_y_clarity"]=d.clarity_gold.map(C2I).astype(int)
        d["_y_evasion"]=d.evasion_gold.map(E2I).astype(int)
    return a,b,c

def prepare():
    from .linear import linear
    files={}
    stats={}
    for arm in ARMS:
        for seed in SEEDS:
            tag=f"{arm}_s{seed}"
            a,b,c=frames(arm,seed)
            stats[tag]=dict(fit=len(a),val=len(b),test=len(c),
                            fit_groups=a.group.nunique(),val_groups=b.group.nunique(),
                            same_test_source=int(c.group.isin(set(a.group)).sum()),
                            same_fit_source=int(a.group.isin(set(c.group)).sum()),
                            answer_seen=int(mask(c,[a,b],"text_b").sum()),
                            mean_words=float(a.text_b.str.split().str.len().mean()),
                            fine=a.evasion_gold.value_counts().to_dict(),
                            labels=a.label.value_counts().to_dict())
            files[tag]=a.uid.to_list()
            files["val"]=b.uid.to_list()
            if arm=="clean":
                assert not stats[tag]["same_test_source"]
                assert not stats[tag]["answer_seen"]
            log(f"{tag} n={len(a)}/{len(b)}/{len(c)} test rows from fit URLs={stats[tag]['same_test_source']}")
            linear([a,b,c],CLARITY,f"{arm}_lr_s{seed}","qa",seed)
            maj=a.label.value_counts().idxmax()
            pred=np.repeat(C2I[maj],len(c))
            out=RES/"linear"/f"{arm}_majority_s{seed}"
            out.mkdir(exist_ok=True,parents=True)
            save_json(dict(majority=maj,test=metrics(c._y_clarity,pred,CLARITY)),out/"run.json")
            pd.DataFrame({"uid":c.uid,"gold":c.label,"pred":maj,
                          **{"p_"+lab:float(lab==maj) for lab in CLARITY}}).to_csv(out/"test.csv",index=False)
    save_json(files,RES/"checks/source_rows.json")
    save_json(stats,RES/"checks/source_splits.json")

def train(arm,seed,mode):
    from .engine import run
    assert mode in modes(RES)
    run(mode,seed,*frames(arm,seed),tag=f"{arm}_{mode}_s{seed}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=["prepare","modes","train"])
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--mode")
    args=p.parse_args()
    if args.job=="prepare":
        prepare()
    elif args.job=="modes":
        print(" ".join(modes(RES)))
    else:
        train(args.arm,args.seed,args.mode)
