"""Certify the permutation, fit-independent controls, and report descriptive changes only."""
from pathlib import Path
import hashlib
import argparse
import numpy as np
import pandas as pd
from .audit import read,js,numeric,probs
from .shuffle import MODELS,RAND
from .results import save_panel,snapshot
from .choice import SEEDS
from src.common import CLARITY,RESULTS,save_json

def changes(u,v):
    pred=u.argmax(1)
    new=v.argmax(1)
    c=np.bincount(pred*3+new,minlength=9).reshape(3,3)
    return dict(flips=int((pred!=new).sum()),flip=float((pred!=new).mean()),
                variation=float(np.abs(u-v).sum(1).mean()/2),
                **{f"c_{a}_{b}":int(c[a,b]) for a in range(3) for b in range(3)})

def run(root):
    root=Path(root)
    home=root/"shuffle"
    rows=[]
    pairs=read(home/"pairing.csv")
    info=js(home/"pairing.json")
    assert len(pairs)==info["usable"]==296 and info["eligible"]==341
    assert info["seed"]==RAND and info["uid_order"]=="ac3df73abddeac3c36e68a35312046ca7ac9fa18ea586749d6e9582f79218558"
    assert info["uid_order"]==hashlib.sha256((home/"pairing.csv").read_bytes()).hexdigest()
    assert pairs.uid.is_unique and sorted(pairs.uid)==sorted(pairs.donor) and (pairs.uid!=pairs.donor).all()
    val=read(root/"checks/qe_val_metadata.csv").set_index("uid")
    left=val.loc[pairs.uid].reset_index(drop=True)
    right=val.loc[pairs.donor].reset_index(drop=True)
    assert left.interview.nunique()==info["interviews"]==40 and left.question.nunique()==info["unique_questions"]
    assert (left.interview!=right.interview).all() and (left.answer!=right.answer).all()
    assert (left.q_tokens==right.q_tokens).all() and (left.q_tokens==pairs.q).all()
    assert left.pair_len.equals(pairs.qa) and left.template_len.equals(pairs.tmpl)
    assert max(left.pair_len.max(),left.template_len.max())<=512
    has=(root/"diagnostics/probe_decisions.csv").exists()
    if has:
        decision=read(root/"diagnostics/probe_decisions.csv")
        valid=decision.loc[decision.keep_same,"uid"]
    total=0
    for model in MODELS:
        for seed in (("fixed",) if model.startswith("lr_") else SEEDS):
            fn=model if seed=="fixed" else f"{model}_s{seed}"
            x=read(home/f"{model}_{seed}.csv")
            assert x.uid.equals(pairs.uid) and x.donor.equals(pairs.donor)
            assert "gold" not in x
            x0,x1=[probs(x,CLARITY,name+"_p_") for name in ("original","permuted")]
            for k,v in (("original",x0),("permuted",x1)):
                assert np.isfinite(v).all() and v.min()>=0 and np.allclose(v.sum(1),1,atol=2e-6)
                assert np.array_equal(v.argmax(1),numeric(x[k],CLARITY))
            if model in ("lr_answer","answer_direct"):assert np.array_equal(x0,x1)
            if model=="lr_question":
                assert np.allclose(x0[pd.Index(x.uid).get_indexer(x.donor)],x1,atol=1e-10,rtol=0)
            if model.startswith("lr_"):
                ref=read(root/("linear/qe_"+model[3:]+"/val.csv"))
                orig=probs(ref.set_index("uid").loc[x.uid],CLARITY)
            else:
                ref,pv,_,_=snapshot(root,model.removesuffix("_direct"),seed,"direct","val")
                orig=pv["direct"][pd.Index(ref.uid).get_indexer(x.uid)]
            assert set(x.uid).issubset(set(ref.uid))
            check=dict(max_main_change=float(np.abs(orig-x0).max()),
                       changed_vs_main=int((orig.argmax(1)!=x0.argmax(1)).sum()))
            stat=dict(name=model,seed=seed)
            def one(keys,block,u,v):
                assert len(keys)==len(u)==len(v)
                return dict(**stat,block=block,n=len(keys),interviews=int(val.loc[keys].interview.nunique()),**changes(u,v))
            rows.append(dict(**one(x.uid,"all",x0,x1),**check))
            if has:
                d=read(root/f"diagnostics/probe/{fn}.csv")
                original=d.loc[d.variant.eq("original")].set_index("uid").loc[valid]
                same=d.loc[d.variant.eq("paraphrase")].set_index("uid").loc[valid]
                assert original.cut.equals(same.cut) and original.words.equals(same.words)
                keys=x.uid[x.uid.isin(valid[~original.cut.to_numpy()])]
                ids=pd.Index(x.uid).get_indexer(keys)
                assert np.all(ids>=0)
                before=probs(original.loc[keys],CLARITY)
                after=probs(same.loc[keys],CLARITY)
                assert np.allclose(np.abs(before-x0[ids]),0,atol=.01)
                rows.append(one(keys,"matched_permuted",x0[ids],x1[ids]))
                rows.append(one(keys,"matched_same",before,after))
            total+=1
    assert total==21
    p=save_panel(root,"shuffle",rows,["name","block","n","interviews"],list(changes(x0,x1)))
    summary=dict(**info,models=len(MODELS),fits=total,has_paraphrases=has,
                 matched=int(p.loc[p.block=="matched_same","n"].iloc[0]) if has else 0)
    save_json(summary,root/"checks/shuffle.json")
    print("Verified cross-interview permutation:",summary)
    return p

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    run(p.parse_args().root)

