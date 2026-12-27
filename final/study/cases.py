"""Select fixed error examples without editing any labels. Text is for authorized local reading only."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from src.common import CLARITY,RESULTS
from .audit import read,probs

def pick(root):
    root=Path(root)
    m=read(root/"checks/qe_test_metadata.csv")
    x=read(root/"selected/qe/main_representative/predictions.csv")
    assert x.id.equals(m.uid) and x.gold.equals(m.gold)
    p=probs(x,CLARITY)
    d=m[["uid","gold","fine","coarse_votes","fine_votes","q_words","a_words","n_chunks",
         "template_len","fit_interview","val_interview"]].copy()
    d["pred"]=x.prediction
    d["confidence"]=p.max(1)
    d["true_probability"]=p[np.arange(len(p)),[CLARITY.index(s) for s in m.gold]]
    d["seed"]=x.seed
    d["top_gap"]=np.sort(p,axis=1)[:,2]-np.sort(p,axis=1)[:,1]
    errors=d[d.gold!=d.pred]
    parts=[]
    for a in CLARITY:
        for b in CLARITY:
            group=errors[(errors.gold==a)&(errors.pred==b)].sort_values(
                ["confidence","uid"],ascending=[False,True])
            if len(group):
                rows=group.iloc[[0,-1]] if len(group)>1 else group.iloc[:1]
                parts.append(rows.assign(cell_count=len(group),choice=["max","min"][:len(rows)]))
    assert sum(q.cell_count.iloc[0] for q in parts)==len(errors)
    cases=pd.concat(parts) if parts else errors.assign(cell_count=0,choice="")
    assert cases.uid.is_unique
    # Also inspect both tails of confidence on actually truncated examples separately.
    multi=errors[errors.n_chunks>1].sort_values(["confidence","uid"],ascending=[False,True])
    tails=multi.iloc[[0,-1]] if len(multi)>1 else multi.iloc[:1]
    extra=tails.assign(cell_count=len(multi),choice=["multi_max","multi_min"][:len(tails)])
    selected=pd.concat([cases,extra]).reset_index(drop=True)
    selected.insert(0,"case",np.arange(1,len(selected)+1))
    out=root/"selected/qe/error_index.csv"
    selected.to_csv(out,index=False,float_format="%.16g")
    return selected

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--show",type=int,nargs="+",help="show specified cases on your local machine with authorized raw data")
    a=p.parse_args()
    d=pick(a.root)
    if a.show:
        x=pd.read_json(a.root/"data/qevasion_test.jsonl",lines=True).set_index("uid")
        for s in a.show:
            v=d.query("case==@s").iloc[0]
            print(s,v.uid,v.gold,"->",v.pred,v.fine,v.coarse_votes,v.fine_votes,v.n_chunks,round(v.confidence,4))
            print(x.at[v.uid,"text_a"])
            print(x.at[v.uid,"text_b"])
    else:
        print(d[["case","uid","gold","pred","choice","cell_count","confidence","coarse_votes",
                 "n_chunks","a_words"]].round(3).to_string(index=False))

if __name__=="__main__":main()
