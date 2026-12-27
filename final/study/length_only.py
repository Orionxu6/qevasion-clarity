"""Post-hoc length negative controls. Use no tokens, characters or target labels as inputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.common import RESULTS, CLARITY, WGM_LABELS, save_json
from .audit import read, get_meta, numeric
from .results import predictions,score

def run(root):
    root=Path(root)
    out=root/"diagnostics"/"length_only"
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    bands=[]
    for dataset,tag,labs in [("qe","single_s42",CLARITY),("wgm","w100_base_s42",WGM_LABELS)]:
        tr,val,te=(get_meta(root,tag,s) for s in ("train","val","test"))
        y,z,g=[numeric(d.gold,labs) for d in (tr,val,te)]
        for split,d in [("fit",tr),("val",val),("test",te)]:
            idx=pd.cut(d.a_words,[-1,50,100,200,400,np.inf],labels=["0-50","51-100","101-200","201-400","401+"])
            for band,h in d.groupby(idx,observed=True):
                bands.append(dict(task=dataset,split=split,answer_words=str(band),n=len(h),
                                  **{f"n_{j}":int((h.gold==lab).sum()) for j,lab in enumerate(labs)}))
        for name,fields in [("a",["a_words"]),("qa",["a_words","q_words"])]:
            x,v,t=[np.log1p(d[fields].to_numpy(dtype=float)) for d in (tr,val,te)]
            best=(-1,None,None)
            for c in [0.25,1.,4.]:
                obj=make_pipeline(StandardScaler(),LogisticRegression(C=c,random_state=42,
                                                                      class_weight="balanced",max_iter=3000))
                obj.fit(x,y)
                f=score(z,obj.predict(v),labs)["macro_f1"]
                if f>best[0]:
                    best=f,c,obj
            f,c,obj=best
            for s,d,u in [("val",val,v),("test",te,t)]:
                df=predictions(d,obj.predict_proba(u),labs)
                assert (df.pred.to_numpy()==np.array(labs)[obj.predict(u)]).all()
                df.to_csv(out/f"{dataset}_{name}_{s}.csv",index=False)
            rows.append(dict(task=dataset,view=name,fit_n=len(tr),val_n=len(val),test_n=len(te),
                             C=c,val_f1=f,**score(g,obj.predict(t),labs)))
    (root/"tables").mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(root/"tables/length_only.csv",index=False)
    pd.DataFrame(bands).to_csv(root/"tables/length_bands.csv",index=False)
    print(pd.DataFrame(rows)[["task","view","val_f1","accuracy","macro_f1"]].round(4).to_string(index=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    run(p.parse_args().root)
