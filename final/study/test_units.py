"""Cheap CPU invariants for the paired, hierarchy, decoder and window controls."""
import hashlib
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from src.common import pretrained
from src.common import RESULTS, C2I, E2I, EVASION, CLARITY, log, save_json
from src.data import load_split
from .engine import CFG, PARENT, SUM, dataset, readouts
from .paired import CommonPrefix, PairBatches, extra_loss
from .splits import qe_fold, wgm_frames

def check_gradient():
    rng = torch.Generator().manual_seed(42)
    z = torch.randn(16,9,generator=rng,dtype=torch.double,requires_grad=True)
    y = torch.randint(9,(16,),generator=rng)
    par = torch.tensor(PARENT)
    top = par[y]
    m = par[None,:]==top[:,None]
    loss = F.cross_entropy(z,y) - torch.logsumexp(z.log_softmax(-1).masked_fill(~m,-torch.inf),-1).mean()
    alt = F.cross_entropy(z,y)+F.nll_loss((z.softmax(-1)@torch.tensor(SUM)).log(),top)
    grad = torch.autograd.grad(loss,z,retain_graph=True)[0]
    grad2 = torch.autograd.grad(alt,z)[0]
    assert torch.allclose(grad,grad2) and torch.allclose(loss,alt)
    for n in (2,7,8):
        zz = torch.randn(n,3,generator=rng,requires_grad=True)
        yy = torch.arange(n)%3
        items = [{"pair_start":int(i%2==0 and i+1<n)} for i in range(n)]
        p2 = extra_loss(zz,yy,items,"p2")
        exp = 2*sum(F.softplus(-(zz[i,yy[i]]+zz[i+1,yy[i+1]]-zz[i,yy[i+1]]-zz[i+1,yy[i]]))
                    for i in range(0,n-1,2))
        assert torch.allclose(p2,exp)
        assert torch.allclose(extra_loss(zz,yy,items,"p1"),F.cross_entropy(zz[:n//2*2],yy[:n//2*2],reduction="sum"))
        assert extra_loss(zz,yy,items,"p0").item()==0
        zz2 = zz[:1].repeat(n,1)
        assert abs(extra_loss(zz2,yy,items,"p2").item()-2*(n//2)*math.log(2))<1e-5
    probs = torch.rand(1000,9,generator=rng).softmax(-1).numpy()
    o = readouts({"evasion":probs})
    assert not np.any((o["marginal"].argmax(1)==0)&(o["hard"].argmax(1)!=0))
    log("gradients, hard and marginal decoding, fixed-answer rank term: passed")
    return float((grad-grad2).abs().max())

def run():
    maxgrad = check_gradient()
    tok = pretrained(AutoTokenizer, os.environ.get("TEST_TOKENIZER",CFG["roberta"]["model_name"]))
    results = dict(gradient_delta=maxgrad)
    for s in ("train","val","test"):
        df=load_split("qevasion_"+s)
        df["_y_clarity"]=df.clarity_gold.map(C2I)
        df["_y_evasion"]=df.evasion_gold.map(E2I)
        ds=CommonPrefix(df,tok)
        q = tok(df.text_a.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
        a = tok(df.text_b.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
        pair=dataset(df,tok,"single")
        ordinary=dataset(df,tok,"chunk")
        first=dataset(df,tok,"first")
        repeated=dataset(df,tok,"repeat")
        seen={}
        for i,(qi,ai) in enumerate(zip(q,a)):
            budget=508-len(qi)
            assert len(qi)<254
            assert pair[i]["input_ids"]==[tok.cls_token_id]+qi+[tok.sep_token_id]*2+ai[:budget]+[tok.sep_token_id]
            prefix=ds[i]["input_ids"][len(qi)+3:-1]
            assert prefix==ai[:len(prefix)] and len(prefix)<=budget
            k=(df.group.iloc[i],df.text_b.iloc[i])
            assert seen.setdefault(k,prefix)==prefix
            o,r=ordinary[i]["chunks"],repeated[i]["chunks"]
            assert len(o)==len(r) and o[0]==r[0]==first[i]["chunks"][0]
            n=len(tok("Question: "+df.text_a.iloc[i]+"\nAnswer:",add_special_tokens=False)["input_ids"])
            for x,v in zip(o,r):
                assert len(x)==len(v)<=512
                assert x[n+1:]==v[n+1:] and v[1:n+1]==o[0][1:n+1]
        audit={"n":len(df),"pair_over":int(sum(len(u)+len(v)+4>512 for u,v in zip(q,a))),
               "pair_equal":int(sum(len(u)+len(v)+4==512 for u,v in zip(q,a))),
               "multi":int(sum(k>1 for k in ordinary.n_chunks)),
               "residual":int(sum(ordinary.truncated)),
               "common_truncated":int(sum(ds.truncated))}
        if s=="train":
            sampler=PairBatches(df,ds,42,16)
            for ep in range(1,6):
                order=sampler.schedule(ep)
                assert order==sampler.schedule(ep)
                for j,(x,m) in enumerate(order):
                    if m:
                        y=order[j+1][0]
                        assert j//8==(j+1)//8
                        assert df.text_b.iloc[x]==df.text_b.iloc[y] and df.group.iloc[x]==df.group.iloc[y]
                        assert df.text_a.iloc[x]!=df.text_a.iloc[y] and df.label.iloc[x]!=df.label.iloc[y]
            audit["eligible"]=len(sampler.edges)
            for _ in range(5):
                assert sum(len(t) for t in sampler)==len(df)
            audit["matched_each_epoch"]=[r["n_pairs"] for r in sampler.records]
        results[s]=audit
        log(f"{s} {audit}")
    outs=[d for i in range(5) for d in qe_fold(i)[2].uid]
    assert len(set(outs))==len(outs)==3448
    a,b,c=wgm_frames(42,100)
    assert (len(a),len(b),len(c))==(34147,3787,1720)
    save_json(results,Path(RESULTS)/"checks/units.json")
    log("all checks passed")
if __name__=="__main__":
    run()
