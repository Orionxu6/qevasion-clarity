"""Content sensitivity under equal-length question reassignment across interviews.

Does not create labels for artificial pairs. See notes/shuffle.md.
"""
import argparse
from pathlib import Path
import os
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer
from src.common import CLARITY,RESULTS,pretrained,save_json,log
from src.data import load_split,CFG
from .choice import SEEDS

HERE=Path(RESULTS)/"shuffle"
RAND=20261227
ARMS=("single","answer","first","p0_single","p1_single","p2_single")
MODELS=["lr_question","lr_answer","lr_qa",*[m+"_direct" for m in ARMS]]

def assignment(source, tok):
    assert list(source)==["uid","group","text_a","text_b"] and len(source)==522
    d=source.copy().reset_index(drop=True)
    def encode(x):
        return tok(x.tolist(),add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
    template="Question: "+d.text_a+"\nAnswer:"
    q=encode(d.text_a)
    repeated=encode(template)
    a=encode(d.text_b)
    full=encode(template+" "+d.text_b)
    ans=encode(" "+d.text_b)
    assert all(p+s==w for p,s,w in zip(repeated,ans,full))
    content=CountVectorizer(binary=True,stop_words="english")
    both=content.fit_transform((d.text_a+" "+d.text_b).tolist())
    words=content.transform(d.text_a.tolist())
    d["q"]=list(map(len,q))
    d["t"]=list(map(len,repeated))
    d["qa"]=d.q+np.array(list(map(len,a)))+4
    d["tmpl"]=np.array(list(map(len,full)))+2
    eligible=(d.qa.le(512)&d.tmpl.le(512)&(words.getnnz(axis=1)>=2)).values
    eligible_id=np.flatnonzero(eligible)
    m=d.loc[eligible_id]
    def same(key):
        vec=m[key].to_numpy()
        return vec[:,None]==vec[None,:]
    clear=(both[eligible_id]@words[eligible_id].T).toarray()==0
    ok=clear&clear.T&~same("group")&~same("text_b")&same("q")&same("t")
    assert (ok==ok.T).all() and not np.diag(ok).any()
    n=len(m)
    cost=np.where(ok,np.random.default_rng(RAND).random(ok.shape)/(n+1),n+1.)
    np.fill_diagonal(cost,1.)
    i,j=linear_sum_assignment(cost)
    keep=i!=j
    assert ok[i[keep],j[keep]].all()
    i,j=eligible_id[i[keep]],eligible_id[j[keep]]
    assert sorted(i)==sorted(j)
    original=d.iloc[i].reset_index(drop=True)
    changed=original.copy()
    changed["text_a"]=d.text_a.iloc[j].values
    pairs=original[["uid","q","t","qa","tmpl"]].copy()
    pairs["donor"]=d.uid.iloc[j].values
    assert (pairs.uid!=pairs.donor).all()
    assert (original.text_b==changed.text_b).all()
    after_q=encode(changed.text_a)
    assert all(r==q[donor] for r,donor in zip(after_q,j))
    for x in (original,changed):
        seq=tok(x.text_a.tolist(),x.text_b.tolist(),verbose=False)["input_ids"]
        buf=tok(("Question: "+x.text_a+"\nAnswer: "+x.text_b).tolist(),verbose=False)["input_ids"]
        for base,pre,alp,raw in zip(i,x.q,seq,buf):
            assert len(alp)==d.qa.at[base]<=512 and len(raw)==d.tmpl.at[base]<=512
            assert alp[pre+3:-1]==a[base] and raw[len(repeated[base])+1:-1]==ans[base]
    audit=dict(rows=len(source),eligible=n,usable=int(len(i)),unique_questions=int(original.text_a.nunique()),
               interviews=int(original.group.nunique()),symmetric_edges=int(ok.sum()//2),seed=RAND,
               fixed_answer_tokens=True,question_permutation=True,
               uid_order=hashlib.sha256(pairs.to_csv(index=False,lineterminator="\n").encode()).hexdigest())
    return pairs,original,changed,audit

def run(prepare=False):
    from transformers import AutoTokenizer
    tok=pretrained(AutoTokenizer,os.environ.get("TEST_TOKENIZER",CFG["roberta"]["model_name"]))
    d=load_split("qevasion_val")[["uid","group","text_a","text_b"]]
    pairs,left,right,checks=assignment(d,tok)
    HERE.mkdir(exist_ok=True,parents=True)
    if (HERE/"pairing.json").exists():
        assert checks==json.loads((HERE/"pairing.json").read_text())
        pd.testing.assert_frame_equal(pairs,pd.read_csv(HERE/"pairing.csv"))
    else:
        pairs.to_csv(HERE/"pairing.csv",index=False)
        save_json(checks,HERE/"pairing.json")
    print("Cross-interview question allocation",checks,flush=True)
    if prepare:return
    from .diagnose import spec,model_probs,checkpoint
    from .engine import make_model,load_weights
    from src.tfidf import joined,make_pipe
    def record(model,seed,x,y):
        assert x.shape==y.shape==(len(left),3)
        out=pairs[["uid","donor"]].copy()
        for name,p in [("original",x),("permuted",y)]:
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=2e-6)
            out[name]=np.asarray(CLARITY)[p.argmax(1)]
            for c,label in enumerate(CLARITY):
                out[name+"_p_"+label]=p[:,c]
        out.to_csv(HERE/f"{model}_{seed}.csv",index=False,float_format="%.17g")
        log(f"Complete {model}/{seed} n={len(out)}")
    tr=load_split("qevasion_train")
    y=tr.label.map(dict(zip(CLARITY,range(3))))
    for v in ("qa","answer","question"):
        cfg=json.loads((Path(RESULTS)/f"linear/qe_{v}/run.json").read_text())
        def text(x):
            return joined(x) if v=="qa" else x.text_b.tolist() if v=="answer" else x.text_a.tolist()
        model=make_pipe([1,2],"balanced",cfg["C"],42).fit(text(tr),y)
        record("lr_"+v,"fixed",model.predict_proba(text(left)),model.predict_proba(text(right)))
    for arm in ARMS:
        mode,scale=spec(arm)
        for s in SEEDS:
            model=make_model(mode,s,scale)
            load_weights(model,checkpoint(arm,s,"direct"))
            vals=[model_probs(x,model,tok,mode)["direct"] for x in (left,right)]
            record(arm+"_direct",s,*vals)
            del model

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    run(p.parse_args().prepare)

