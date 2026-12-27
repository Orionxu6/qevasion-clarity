"""Linear controls with matched labels, examples and regularization search."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.common import CLARITY, WGM_LABELS, RESULTS, load_json, save_json, log, metrics
from src.data import CFG, load_split
from src.tfidf import make_pipe, joined
from .splits import wgm_frames, KEYS

RES = Path(RESULTS)
PATH = RES / "linear"

def view(df, how):
    if how=="qa":
        return joined(df)
    return df["text_a" if how=="question" else "text_b"].tolist()

def linear(data, labs, tag, how, seed):
    path = PATH/tag
    path.mkdir(parents=True,exist_ok=True)
    if (path/"run.json").exists():
        log(f"skip completed {tag}")
        return
    tr,va,te = data
    t0 = time.perf_counter()
    enc = {label:k for k,label in enumerate(labs)}
    y,z = tr.label.map(enc).to_numpy(), va.label.map(enc).to_numpy()
    # Cache text features across C; never fit on the validation or test set.
    vec = make_pipe([1,2],"balanced",1.,seed).named_steps["tfidf"]
    xt = vec.fit_transform(view(tr,how))
    xv = vec.transform(view(va,how))
    vals = []
    best = None
    for c in CFG["tfidf"]["C_grid"]:
        lr = LogisticRegression(C=c,class_weight="balanced",max_iter=3000,random_state=seed)
        lr.fit(xt,y)
        f1 = metrics(z,lr.predict(xv),labs)["macro_f1"]
        vals.append(dict(C=c,val=f1))
        if best is None or best[0]<f1:
            best = f1,c,lr
    f1,c,lr = best
    record = dict(train=len(tr),val_grid=vals,seed=seed,C=c,vocab=len(vec.vocabulary_),
                  class_weight="balanced",view=how,ngram=[1,2])
    for s,d,x in [("val",va,xv),("test",te,vec.transform(view(te,how)))]:
        p = lr.predict_proba(x)
        pred = p.argmax(1)
        assert (pred == lr.predict(x)).all()
        record[s] = metrics(d.label.map(enc),pred,labs)
        pd.DataFrame({"uid":d.uid,"gold":d.label,"pred":np.asarray(labs)[pred],
                      **{"p_"+lab:p[:,k] for k,lab in enumerate(labs)}}).to_csv(path/f"{s}.csv",index=False)
    record["wall_sec"] = round(time.perf_counter()-t0,2)
    save_json(record,path/"run.json")
    log(f"{tag} validation F1={f1:.5f} C={c} vocab={xt.shape[1]} time={record['wall_sec']:.1f}s")

def legacy():
    recovered = Path("checks/direct_tfidf_recovered.csv")
    if recovered.exists():
        a,b = pd.read_csv(recovered),pd.read_csv(RES/"transfer/direct_tfidf_predictions_test.csv")
        assert list(a.uid)==list(b.uid) and list(a.gold)==list(b.gold)
        count = int((a.prediction!=b.pred).sum())
        diff = float((a.filter(regex="^source_p_")-b.filter(regex="^source_p_")).abs().max().max())
        assert len(a)==1720 and count==0 and diff<1e-8
        save_json(dict(n=len(a),different_preds=count,maximum_delta=diff),
                  RES/"checks/rebuilt_vs_recovered.json")
        log(f"rebuilt vs restored: {len(a)} rows; {count} changed; max |delta|={diff:.3g}")

def main():
    legacy()
    data = tuple(load_split("qevasion_"+s) for s in ("train","val","test"))
    for kind in ("question","answer","qa"):
        linear(data,CLARITY,"qe_"+kind,kind,42)
    q = load_json(RES/"qevasion/metrics_tfidf.json")
    assert q["best_tfidf"]=="tfidf_ng12_bal"
    for split in ("test","val"):
        a = pd.read_csv(RES/"qevasion"/q["best_tfidf"]/f"predictions_{split}.csv")
        b = pd.read_csv(PATH/"qe_qa"/f"{split}.csv")
        assert list(a.uid)==list(b.uid) and list(a.pred)==list(b.pred)
        assert np.allclose(a.filter(regex="^p_"),b.filter(regex="^p_"))
    for pct in (10,30,100):
        for seed in KEYS:
            data = wgm_frames(seed,pct)
            if pct==100 and seed==42:
                linear(data,WGM_LABELS,"w100_question_s42","question",42)
            for kind in ("qa","answer"):
                linear(data,WGM_LABELS,f"w{pct}_{kind}_s{seed}",kind,seed)
            # With nearly tied counts the training majority can change as the budget changes.
            tr,va,te = data
            k = int(np.argmax(np.bincount(tr._y_refusal.to_numpy(),minlength=2)))
            p = np.repeat(k,len(te))
            out = PATH/f"w{pct}_majority_s{seed}"
            out.mkdir(exist_ok=True,parents=True)
            save_json(dict(majority=WGM_LABELS[k],test=metrics(te._y_refusal,p,WGM_LABELS)),out/"run.json")
            pd.DataFrame(dict(uid=te.uid,gold=te.label,pred=WGM_LABELS[k],
                              p_compliance=float(k==0),p_refusal=float(k==1))).to_csv(out/"test.csv",index=False)
if __name__=="__main__":
    main()
