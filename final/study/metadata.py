"""Text-free split metadata and descriptive diagnostics. Store no interview URL or prompt."""
from pathlib import Path
from collections import Counter
from itertools import combinations

import os
import hashlib
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.common import pretrained
from src.common import RESULTS, CLARITY, EVASION, EVASION_TO_CLARITY, log, save_json
from src.data import load_split, CFG
from .splits import key

RES=Path(RESULTS)
OUT=RES/"checks"
def codes(d):
    return pd.factorize(d,sort=False)[0]

def tokens(tok,text):
    return tok(text,add_special_tokens=False,verbose=False)["input_ids"]

def profile(tok,df):
    q=tokens(tok,df.text_a.tolist())
    a=tokens(tok,df.text_b.tolist())
    v=pd.DataFrame({"uid":df.uid,"gold":df.label,"q_words":df.text_a.str.split().str.len(),
                    "a_words":df.text_b.str.split().str.len(),
                    "q_tokens":list(map(len,q)),"a_tokens":list(map(len,a))})
    v["pair_len"]=v.q_tokens+v.a_tokens+4
    v["truncated"]=v.pair_len>512
    v["prompt_cut"]=v.truncated & (v.q_tokens>254)
    v["answer_cut"]=v.truncated & (v.a_tokens>254)
    v["question"]=codes(df.text_a)
    v["answer"]=codes(df.text_b)
    v["pair"]=codes(pd.MultiIndex.from_frame(df[["text_a","text_b"]]))
    return v

def general_stats(df,m):
    q=df.text_a
    a=df.text_b
    return dict(n=len(df),missing=int((df.label.isna()|q.str.len().eq(0)|a.str.len().eq(0)).sum()),
                repeated_pairs=int(df.duplicated(["text_a","text_b"]).sum()),
                conflicting_coarse=int((df.groupby(["text_a","text_b"]).label.nunique()>1).sum()),
                labels=df.label.value_counts().to_dict(),over=int(m.truncated.sum()),
                exact512=int((m.pair_len==512).sum()),q_only=int((m.prompt_cut&~m.answer_cut).sum()),
                a_only=int((m.answer_cut&~m.prompt_cut).sum()),both=int((m.answer_cut&m.prompt_cut).sum()),
                fields={h:{"mean":float(m[h].mean()),"median":float(m[h].median()),
                           "p95":float(m[h].quantile(0.95)),"max":int(m[h].max())}
                        for h in ["q_words","a_words","q_tokens","a_tokens","pair_len"]})

def natural_pairs(d):
    pairs=[]
    for (interview,answer),g in d.groupby(["interview","answer"],sort=False):
        for i,j in combinations(g.index,2):
            if d.at[i,"question"]!=d.at[j,"question"]:
                pairs.append(dict(a=d.at[i,"uid"],b=d.at[j,"uid"],interview=interview,answer=answer,
                                  same=d.at[i,"gold"]==d.at[j,"gold"]))
    return pd.DataFrame(pairs)

def prep():
    OUT.mkdir(exist_ok=True,parents=True)
    tok=pretrained(AutoTokenizer, os.environ.get("TEST_TOKENIZER",CFG["roberta"]["model_name"]))
    report={}
    tr,va,te,pool=[load_split(t) for t in ("qevasion_train","qevasion_val","qevasion_test","qe_pool")]
    for name,df in zip(("train","val","test","pool"),(tr,va,te,pool)):
        m=profile(tok,df)
        m["interview"]=codes(df.group)
        m["speaker"]=codes(df.president)
        m["fine"]=df.evasion_gold
        m["fit_interview"]=df.group.isin(set(tr.group))
        m["val_interview"]=df.group.isin(set(va.group))
        m["fit_answer"]=df.text_b.isin(set(tr.text_b))
        m["val_answer"]=df.text_b.isin(set(va.text_b))
        template=("Question: "+df.text_a+"\nAnswer: "+df.text_b).tolist()
        m["template_len"]=np.array(list(map(len,tokens(tok,template))))+2
        m["n_chunks"]=(1+np.ceil(np.maximum(0,m.template_len-512)/256)).clip(upper=4).astype(int)
        m["chunk_cut"]=m.template_len>512+3*256
        m["fine_votes"]=df.evasion_majority_votes
        if name=="test":
            for j in (0,1,2):
                m[f"vote{j+1}"]=df.ann_evasion.map(lambda v:v[j])
            m["coarse_votes"]=[sum(v==y for v in vs) for vs,y in zip(df.ann_clarity,df.clarity_gold)]
        if name=="pool":
            index=pd.read_csv(OUT/"fold_membership.csv")
            assert list(df.uid)==list(index.uid)
            for i in range(5):
                which=index[f"fold{i}"]
                fit=which=="fit"
                m.loc[which=="out","fold"]=i
                m.loc[which=="out","answer_seen_in_fold"]=df.text_b.isin(set(df[fit].text_b)).loc[which=="out"]
            m["fold"]=m.fold.astype(int)
        m.to_csv(OUT/f"qe_{name}_metadata.csv",index=False)
        pairs=natural_pairs(m)
        pairs.to_csv(OUT/f"qe_{name}_pairs.csv",index=False)
        speakers=df.president.value_counts()
        audit=general_stats(df,m)
        audit.update(interviews=int(m.interview.nunique()),answer_types=int(m.answer.nunique()),
                     speakers=speakers.to_dict(),by_length=m.groupby("gold")[["q_words","a_words","pair_len"]].mean().to_dict(),
                     length_groups=m.groupby("gold").truncated.sum().astype(int).to_dict(),
                     multi=int(m.n_chunks.gt(1).sum()),chunk_cut=int(m.chunk_cut.sum()),
                     fine_dist=m.fine.value_counts().to_dict(),
                     mapped_disagreement=int((m.fine.map(EVASION_TO_CLARITY)!=m.gold).sum()),
                     raw_clarity_x_fine=pd.crosstab(m.fine,m.gold).to_dict(),
                     n_pairs=int(len(pairs)),different=int((~pairs.same).sum()),
                     diff_answers=int(pairs[~pairs.same].answer.nunique()),
                     diff_interviews=int(pairs[~pairs.same].interview.nunique()),
                     answer_oracle=int(pd.crosstab(m.answer,m.gold).max(axis=1).sum()))
        if name=="test":
            audit["fine_agreement"]=m.fine_votes.value_counts().to_dict()
            audit["coarse_votes_gold"]=m.coarse_votes.value_counts().to_dict()
            audit["seen_fit"]=int(m.fit_interview.sum())
            audit["seen_val_only"]=int((~m.fit_interview&m.val_interview).sum())
            audit["unseen"]=int((~m.fit_interview&~m.val_interview).sum())
            audit["cross_qa"]=int(len(set(zip(df.text_a,df.text_b))&set(zip(pool.text_a,pool.text_b))))
        report["qe_"+name]=audit
        log(f"QE {name} n={len(df)} pair>512={audit['over']} multi={audit['multi']} disagreement={audit['mapped_disagreement']}")
    mat=pd.read_csv(OUT/"wgm_membership.csv")
    wg=load_split("wgm_pool")
    assert list(wg.uid)==list(mat.uid)
    wtest=load_split("wgm_test")
    for name,df in [("pool",wg),("test",wtest)]:
        m=profile(tok,df)
        m["prompt"]=codes(df.text_a.map(key))
        m["adversarial"]=df.adversarial
        if name=="test":
            extra=pd.read_csv(OUT/"wgm_overlap.csv")
            assert list(extra.uid)==list(df.uid)
            m["q_seen"]=extra.prompt_seen
            m["a_seen"]=extra.answer_seen
        m.to_csv(OUT/f"wgm_{name}_metadata.csv",index=False)
        for label,mask in ([("test",np.ones(len(df),bool))] if name=="test" else
                           [("pool",np.ones(len(df),bool)),("fit",mat.s42_p100=="fit"),("val",mat.s42_p100=="val")]):
            report["wgm_"+label]=general_stats(df[mask],m[mask])
            report["wgm_"+label]["adversarial_counts"]=pd.crosstab(m.loc[mask,"gold"],m.loc[mask,"adversarial"]).to_dict()
        log(f"WGM {name} n={len(df)} pair>512={m.truncated.sum()}")
    save_json(report,OUT/"descriptive.json")
    with (RES/"env"/"all_splits.sha256").open("w") as f:
        for path in sorted((RES/"data").glob("*.jsonl")):
            print(hashlib.sha256(path.read_bytes()).hexdigest(), " results/data/"+path.name,file=f)

if __name__=="__main__":
    prep()
