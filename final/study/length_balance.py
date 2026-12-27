"""Post-hoc diagnostic only: exact-answer-length balancing on WGM test. No threshold tuning."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
from src.common import WGM_LABELS, RESULTS,save_json
from .audit import numeric,read
from .results import save_panel

def balance(root,panel):
    path=Path(root)
    m=read(path/"checks/wgm_test_metadata.csv")
    assert m.prompt.nunique()==1720
    y=numeric(m.gold,WGM_LABELS)
    n=pd.crosstab(m.a_words,m.gold).reindex(columns=WGM_LABELS)
    low=n.min(axis=1)
    count=m.groupby(["a_words","gold"]).a_words.transform("size")
    w=m.a_words.map(low).values/count.values
    tab=pd.crosstab(m.a_words,m.gold,values=w,aggfunc="sum").fillna(0).reindex(columns=WGM_LABELS)
    assert np.allclose(tab.iloc[:,0],tab.iloc[:,1])
    assert int((w>0).sum())==682 and np.isclose(w.sum(),444)
    pd.DataFrame({"uid":m.uid,"a_words":m.a_words,"weight":w}).to_csv(path/"tables/length_weights.csv",index=False)
    save_json({"rows":len(m),"retained":int((w>0).sum()),"total_mass":float(w.sum()),
               "n_lengths_both_classes":int((low>0).sum()),"all_distinct_lengths":len(n)},
              path/"tables/length_balance.json")
    pp=dict(panel)
    for k in ("a","qa"):
        f=read(path/f"diagnostics/length_only/wgm_{k}_test.csv")
        assert list(f.uid)==list(m.uid)
        pp["length_"+k]=[numeric(f.pred,WGM_LABELS)]
    ans=read(path/"diagnostics/length_only/wgm_a_test.csv")
    assert ans.groupby(m.a_words).pred.nunique().max()==1
    out=[]
    for name,preds in pp.items():
        for i,pred in enumerate(preds):
            assert len(pred)==len(y)
            for mode,weight in (("full",np.ones(len(y))),("overlap_rows",(w>0).astype(float)),("balanced",w)):
                p,r,f,s=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0,sample_weight=weight)
                acc=accuracy_score(y,pred,sample_weight=weight)
                if mode=="balanced" and name=="length_a":
                    assert np.isclose(acc,.5) and f.mean()<=.5000001
                out.append(dict(model=name,condition=mode,n=int((weight>0).sum()),mass=round(float(weight.sum()),5),
                                seed=[13,42,87][i] if len(preds)==3 else "fixed",accuracy=acc,
                                macro_f1=f.mean(),f1_positive=f[1],p_positive=p[1],r_positive=r[1]))
    return save_panel(path,"wgm_length_balance",out,["model","condition","n","mass"],
                      ["accuracy","macro_f1","p_positive","r_positive","f1_positive"])

if __name__=="__main__":
    from .transfer_results import transfer
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    d=balance(a.root,transfer(a.root,partial=a.partial))
    print(d.pivot(index="model",columns="condition",values="macro_f1").round(4).to_string())
