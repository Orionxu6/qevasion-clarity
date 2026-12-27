"""Change late windows without changing the model, batch geometry, or first window."""
from pathlib import Path
import argparse
import copy
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from src.roberta import DEVICE,make_collate,prep_qevasion
from src.common import pretrained
from src.common import RESULTS,CLARITY,save_json,log
from .choice import SEEDS
from .engine import dataset,make_model,load_weights,heads_for,CFG,SAVED
from .audit import read,js

NAMES=("chunk","repeat","scale_base_chunk","scale_large_chunk")
VERSIONS=("overlap","question","mask")
COLUMNS=["p_clarity_"+v for v in CLARITY]

def inputs(d,tok):
    c,r=dataset(d,tok,"chunk"),dataset(d,tok,"repeat")
    m=copy.deepcopy(r)
    assert c.n_chunks==r.n_chunks and c.truncated==r.truncated
    qids=tok(("Question: "+d.text_a+"\nAnswer:").tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    aids=tok((" "+d.text_b).tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    for i,(q,a) in enumerate(zip(qids,aids)):
        L=len(q)
        assert 0<L<=254
        covered,played=set(),set()
        for j,(u,v,w) in enumerate(zip(c[i]["chunks"],r[i]["chunks"],m[i]["chunks"])):
            assert len(u)==len(v)==len(w)
            assert u[0]==v[0]==tok.cls_token_id and u[-1]==v[-1]==tok.sep_token_id
            assert v[1:1+L]==q and u[1+L:]==v[1+L:]
            assert u[1:-1]==(q+a)[j*256:j*256+510]
            assert v[1+L:-1]==a[j*256:j*256+510-L]
            lo=max(0,j*256-L)
            hi=min(len(a),j*256+510-L)
            covered.update(range(lo,hi))
            played.update(range(j*256,hi))
            if j:
                assert u[1:1+L]==a[lo:j*256]
                w[1:1+L]=[tok.mask_token_id]*L
            else:
                assert u==v==w
        assert covered==played==set(range(min(len(a),3*256+510-L)))
        assert c.truncated[i]==(len(a)>3*256+510-L)
    return dict(overlap=c,question=r,mask=m),np.array(list(map(len,qids)))

@torch.inference_mode()
def scores(model,ds,tok):
    model.eval()
    loader=DataLoader(ds,batch_size=4,shuffle=False,
                      collate_fn=make_collate(tok.pad_token_id,heads_for("chunk"),True))
    head=model.heads["clarity"]
    out=[]
    for b in loader:
        x,y=b["input_ids"].to(DEVICE),b["attention_mask"].to(DEVICE)
        owners=b["owner"].to(DEVICE)
        with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=DEVICE.type=="cuda"):
            h=model.encoder(input_ids=x,attention_mask=y).last_hidden_state[:,0]
            first=h[torch.cat([owners.new_zeros(1),torch.nonzero(owners[1:]!=owners[:-1]).flatten()+1])]
            assert first.shape[0]==b["n"]
            pool=h.new_full(first.shape,float("-inf")).scatter_reduce(
                0,owners[:,None].expand_as(h),h,reduce="amax",include_self=True)
            a=head(pool).float()
            f=head(first).float()
        # Model.forward applies dropout in evaluation mode, hence both heads are linear.
        assert torch.isfinite(pool).all() and (pool>=first).all()
        z=pool.float()
        z0=first.float()
        # Check additive logit changes in float32, separately from the fp16 inference path.
        check=(head(z)-head(z0))-(z-z0)@head.weight.T
        assert check.abs().max().item()<=2e-5
        out.append(torch.cat([a.softmax(1),f.softmax(1),a,f,(pool>first).float().mean(1,keepdim=True),
                              check.abs().amax(1,keepdim=True)],1).cpu().numpy())
    return np.concatenate(out).astype(float)

def save_trial(root,name,seed,d,tok,sets,lens):
    label=f"{name}_s{seed}"
    m="repeat" if name=="repeat" else "chunk"
    original="question" if m=="repeat" else "overlap"
    scale=name.split("_")[1] if name.startswith("scale") else None
    ep=js(root/f"study/{label}/progress.json")["chosen"]["direct"]
    ref=read(root/f"study/{label}/ep{ep}_test.csv")
    assert ref.uid.equals(d.uid)
    model=make_model(m,seed,scale)
    load_weights(model,SAVED/label/f"ep{ep}.pt")
    mats={key:scores(model,sets[key],tok) for key in VERSIONS}
    ref_p=ref[COLUMNS].to_numpy()
    base=mats[original]
    err=np.max(np.abs(ref_p-base[:,:3]))
    assert err<=1e-6 and np.array_equal(ref_p.argmax(1),base[:,:3].argmax(1)),(err,label)
    multi=np.array(sets[original].n_chunks)>1
    assert multi.sum()==101
    out=root/"diagnostics/windows"/label
    out.mkdir(parents=True,exist_ok=True)
    for key,z in mats.items():
        assert np.array_equal(z[:,:3][~multi],base[:,:3][~multi])
        assert np.array_equal(z[:,3:6],base[:,3:6])
        assert np.array_equal(z[:,3:6][~multi],z[:,:3][~multi])
        assert np.all(z[~multi,12]==0)
        x=pd.DataFrame(dict(uid=d.uid,gold=d.clarity_gold,windows=sets[key].n_chunks,question_len=lens,
                            changed_fraction=z[:,12],linear_residual=z[:,13]))
        for j,lab in enumerate(CLARITY):
            for k,col in enumerate(("p_","first_p_","logit_","first_logit_")):
                x[col+lab]=z[:,3*k+j]
        x.to_csv(out/f"{key}.csv",index=False,float_format="%.17g")
    save_json({"name":label,"seed":seed,"epoch":ep,"original":original,"test_rows":len(d),
               "multi":int(multi.sum()),"probability_max_abs_error":float(err),
               "max_linear_residual":max(float(v[:,13].max()) for v in mats.values())},out/"run.json")
    log(f"{label} epoch {ep}: matched predictions (max error {err:.3g}), first windows and token spans")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["check","main","scale"])
    opt=p.parse_args()
    torch.backends.cudnn.deterministic=True
    tok=pretrained(AutoTokenizer, os.environ.get("TEST_TOKENIZER",CFG["roberta"]["model_name"]))
    tr,va,d=prep_qevasion(heads_for("chunk"))
    if opt.phase=="check":
        for data in (tr,va,d):
            sets,lens=inputs(data,tok)
            log(f"Window indices and overlap/replay/mask assertions passed for {len(data)} records.")
    else:
        sets,lens=inputs(d,tok)
        for name in (NAMES[:2] if opt.phase=="main" else NAMES[2:]):
            for seed in SEEDS:
                save_trial(Path(RESULTS),name,seed,d,tok,sets,lens)
