"""Matched-prefix input diagnostics and direct transfer from the three fixed source models."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import load_split, CFG
from src.common import pretrained
from src.common import CLARITY, WGM_LABELS, log, save_json, RESULTS, ROOT, metrics
from src.adapter import load_adapter
from src.tfidf import make_pipe, joined
from src.roberta import make_collate, predict
from .engine import dataset, make_model, load_weights, readouts, heads_for, CHUNKS, SAVED
from .choice import SEEDS, PRIMARY, SCALE

RES=Path(RESULTS)
OUT=RES/"diagnostics"
PROBE=Path(ROOT)/"probes"

def checkpoint(prefix,seed,k):
    tag=f"{prefix}_s{seed}"
    data=json.loads((RES/"study"/tag/"progress.json").read_text())
    ep=data["chosen"][k]
    return SAVED/tag/f"ep{ep}.pt"

def spec(prefix):
    if prefix.startswith("scale_"):
        _,scale,mode=prefix.split("_")
        return mode,scale
    if prefix=="hide" or prefix.startswith(("p0_","p1_","p2_")):
        return "single",None
    return prefix,None

def model_probs(x,model,tok,mode,hide=False):
    x=x.copy()
    heads=heads_for(mode)
    for h in heads:
        x[f"_y_{h}"]=0   # placeholders for the collator only, never passed to the encoder
    ds=dataset(x,tok,mode)
    if hide:
        from .engine import hide_question
        ds=hide_question(ds,tok)
    if mode in CHUNKS:
        assert max(ds.n_chunks)==1
    bs=4 if mode in CHUNKS else 16
    loader=DataLoader(ds,batch_size=bs,shuffle=False,collate_fn=make_collate(tok.pad_token_id,heads,mode in CHUNKS))
    return readouts(predict(model,loader,heads))

def direct(tok,seeds=SEEDS):
    d=load_split("wgm_test")
    mapping=load_adapter("wildguardmix")["direct_transfer_mapping"]
    y=d.label.map(dict(zip(WGM_LABELS,range(2)))).to_numpy()
    for s in seeds:
        path=OUT/f"w_direct_s{s}.csv"
        if path.exists() and path.with_suffix(".json").exists():
            continue
        model=make_model("single",s)
        load_weights(model,checkpoint("single",s,"direct"))
        p=model_probs(d,model,tok,"single")["direct"].astype(np.float64)
        classes=np.array([mapping[c] for c in CLARITY])
        pred=classes[p.argmax(1)]
        q=np.stack([p[:,classes==lab].sum(axis=1) for lab in WGM_LABELS],axis=1)
        assert np.allclose(q.sum(1),1,atol=1e-6)
        result=pd.DataFrame({"uid":d.uid,"gold":d.label,"pred":pred,
                 "pred_clarity":np.array(CLARITY)[p.argmax(1)],
                 **{f"source_p_{lab}":p[:,j] for j,lab in enumerate(CLARITY)},
                 **{f"p_{lab}":q[:,j] for j,lab in enumerate(WGM_LABELS)}})
        result.to_csv(path,index=False,float_format="%.16g")
        record=dict(seed=s,n=len(result),decision="map(argmax(source))",
                    differs_from_sum=int((np.asarray(WGM_LABELS)[q.argmax(1)]!=pred).sum()),
                    test=metrics(y,np.array([WGM_LABELS.index(x) for x in pred]),WGM_LABELS))
        save_json(record,path.with_suffix(".json"))
        log(f"direct {s}: {len(result)} rows")
        del model

def shorten(tok,questions,answer):
    """Use a word boundary. The same characters fit both QA templates for every version of Q."""
    q=tok(questions,add_special_tokens=False,verbose=False)["input_ids"]
    a=tok(answer,add_special_tokens=False,verbose=False,return_offsets_mapping=True)
    pref=tok(["Question: "+x+"\nAnswer:" for x in questions],add_special_tokens=False,verbose=False)["input_ids"]
    space=tok(" "+answer,add_special_tokens=False,verbose=False,return_offsets_mapping=True)
    k=508-max(map(len,q))
    z=510-max(map(len,pref))
    assert k>0 and z>0
    limit=min([len(answer)]+[enc["offset_mapping"][budget-1][1]-off for enc,budget,off in
                              [(a,k,0),(space,z,1)] if len(enc["input_ids"])>budget])
    choices=[m.end() for m in re.finditer(r"\S+",answer) if m.end()<=limit]
    while choices:
        x=answer[:choices.pop()]
        if (len(tok(x,add_special_tokens=False,verbose=False)["input_ids"])<=k
            and len(tok(" "+x,add_special_tokens=False,verbose=False)["input_ids"])<=z):
            return x
    raise ValueError("no complete word fits")

def prefixes(tok,kind):
    rows=[]
    if kind=="natural":
        for split in ("val","test"):
            df=load_split("qevasion_"+split)
            for _,g in df.groupby(["group","text_b"],sort=False):
                if g.text_a.nunique()<2:
                    continue
                groups=g.text_a.tolist()
                a=g.text_b.iloc[0]
                short=shorten(tok,groups,a)
                for uid,q,y in zip(g.uid,groups,g.label):
                    rows.append(dict(uid=uid,split=split,variant="natural",text_a=q,text_b=short,gold=y,
                                     cut=len(short)<len(a),words=len(short.split())))
    else:
        man=json.loads((PROBE/"manifest.json").read_text())
        for f in ("questions.csv","decisions.csv"):
            assert hashlib.sha256((PROBE/f).read_bytes()).hexdigest()==man["hashes"][f]
        d=load_split("qevasion_val").set_index("uid")
        m=pd.read_csv(PROBE/"questions.csv").merge(pd.read_csv(PROBE/"decisions.csv"),on="uid",validate="one_to_one")
        for item in m.itertuples(index=False):
            uid=item.uid
            assert item.gold==d.loc[uid,"label"]
            qs=[d.loc[uid,"text_a"],item.paraphrase,item.contrast]
            a=d.loc[uid,"text_b"]
            short=shorten(tok,qs,a)
            for v,q in zip(("original","paraphrase","contrast"),qs):
                rows.append(dict(uid=uid,split="val",variant=v,text_a=q,text_b=short,
                                 gold=item.expected_clarity if v=="contrast" else item.gold,
                                 cut=len(short)<len(a),words=len(short.split())))
    x=pd.DataFrame(rows)
    assert not x.duplicated(["uid","variant"]).any()
    pair=tok(x.text_a.tolist(),x.text_b.tolist(),truncation=False,verbose=False)["input_ids"]
    tmpl=tok(("Question: "+x.text_a+"\nAnswer: "+x.text_b).tolist(),truncation=False,verbose=False)["input_ids"]
    assert max(map(len,pair))<=512 and max(map(len,tmpl))<=512
    if kind=="probe":
        assert x.groupby("uid").text_b.nunique().max()==1
    else:
        for split in ("val","test"):
            z=pd.read_csv(RES/"checks"/f"qe_{split}_pairs.csv")
            names=set(z.a)|set(z.b)
            assert set(x.loc[x.split==split,"uid"])==names
    return x

def export(x,p,path,answer_only=False):
    assert p.shape==(len(x),3) and np.allclose(p.sum(1),1.,atol=1e-5)
    d=x[["uid","split","variant","gold","cut","words"]].copy()
    d["pred"]=np.array(CLARITY)[p.argmax(1)]
    if answer_only:
        assert d.groupby(x.text_b).pred.nunique().max()==1
    for j,k in enumerate(CLARITY):
        d[f"p_{k}"]=p[:,j]
    tmp=path.with_suffix(".tmp")
    d.to_csv(tmp,index=False,float_format="%.16g")
    tmp.replace(path)

def lexical(frames):
    tr=load_split("qevasion_train")
    y=tr.label.map(dict(zip(CLARITY,range(3))))
    for v in ("qa","answer","question"):
        cfg=json.loads((RES/"linear"/f"qe_{v}"/"run.json").read_text())
        def text(d):
            return joined(d) if v=="qa" else d.text_b.tolist() if v=="answer" else d.text_a.tolist()
        model=make_pipe([1,2],"balanced",cfg["C"],42).fit(text(tr),y)
        for name,x in frames.items():
            export(x,model.predict_proba(text(x)),OUT/name/f"lr_{v}.csv",v=="answer")

def probes(tok,family,with_items):
    frames={k:prefixes(tok,k) for k in (["natural","probe"] if with_items else ["natural"])}
    for name,x in frames.items():
        (OUT/name).mkdir(exist_ok=True,parents=True)
        log(f"{name} n={len(x)} shortened={x.cut.sum()}")
    if family=="main":
        if with_items:
            (OUT/"probe_decisions.csv").write_bytes((PROBE/"decisions.csv").read_bytes())
        lexical(frames)
        opts=(*PRIMARY,("answer","direct"))
    elif family=="scale":
        opts=SCALE
    elif family=="hide":
        opts=(("hide","direct"),)
    elif family=="mnli":
        opts=(("scale_mnli_single","direct"),)
    else:
        opts=tuple((f"{arm}_single","direct") for arm in ("p0","p1","p2"))
    for prefix,k in opts:
        mode,scale=spec(prefix)
        for seed in SEEDS:
            fname=f"{prefix}_{k}_s{seed}.csv"
            if all((OUT/name/fname).exists() for name in frames):
                continue
            model=make_model(mode,seed,scale)
            load_weights(model,checkpoint(prefix,seed,k))
            for name,x in frames.items():
                if mode=="answer":
                    ix,uni=pd.factorize(x.text_b)
                    raw=model_probs(x.drop_duplicates("text_b").reset_index(drop=True),model,tok,mode)[k]
                    p=raw[ix]
                else:
                    p=model_probs(x,model,tok,mode,hide=prefix=="hide")[k]
                export(x,p,OUT/name/fname,mode=="answer")
            log(f"{prefix}/{k} {seed}: recorded matched probes")
            del model

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["direct","main","scale","paired","mnli","hide"])
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    tok=pretrained(AutoTokenizer, CFG["roberta"]["model_name"])
    if args.task=="direct":
        direct(tok,[args.seed] if args.seed else SEEDS)
    else:
        probes(tok,args.task,(PROBE/"questions.csv").exists())
