"""Adapted replication of Thomas et al. (2024), encoder arm. See notes/original.md."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import os
import numpy as np
import pandas as pd

from src.common import pretrained
from src.common import ROOT,RESULTS,CLARITY,EVASION,EVASION_TO_CLARITY,log,set_seed,save_json,metrics
from src.data import CFG,load_split
from .choice import SEEDS
from .splits import key

HOME=Path(RESULTS)/"origin"
MODES=("clarity","strategy")
PARTS=("right","keep","mask")
SIZES={"train":(2926,1843),"val":(522,345),"test":(308,174)}

def group(arr):
    return pd.factorize(pd.Series(list(map(tuple,arr))),sort=False)[0]

def sequence(texts,tok):
    """Separate fields are BPE-checked against a full encoding of the concatenated string."""
    def encode(x):
        return tok(x if isinstance(x,str) else x.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    a="Question: "+texts.interview_question+"\n\nAnswer:"
    b=" "+texts.text_b
    c="\n\nSubanswer:"
    d=" "+texts.text_a
    g=encode(a+b+c+d)
    j=encode(c)
    for (p,q,r,u) in zip(encode(a),encode(b),encode(d),g):
        assert p+q+j+r==u
        yield p,q,j,r

def inputs(frame,part,tok):
    views={k:[] for k in (PARTS if part=="test" else ("right",))}
    info=[]
    for row,(p,q,j,r) in zip(frame.itertuples(index=False),sequence(frame,tok)):
        raw=p+q+j+r
        max_a=510-len(p)-len(j)-len(r)
        cut=len(raw)>510
        n=min(len(r),max(0,510-len(p)-len(q)-len(j)))
        info.append(dict(uid=row.uid,words=len(row.text_b.split()),source=len(p),body=len(q),marker=len(j),
                         target=len(r),total=len(raw)+2,cut=cut,kept=n,absent=n==0,
                         partial=0<n<len(r),substring=key(row.text_a) in key(row.interview_question)))
        views["right"].append(raw[:510])
        if part=="test":
            assert max_a>0
            prefix=p+q[:max_a]+j
            views["keep"].append(prefix+r)
            views["mask"].append(prefix+([tok.mask_token_id]*len(r) if cut else r))
            assert len(views["keep"][-1])==len(views["mask"][-1])==len(views["right"][-1])
            assert (views["right"][-1]==views["keep"][-1])==(not cut)
    meta=pd.DataFrame(info)
    assert (len(meta),int((~meta.cut).sum()))==SIZES[part]
    assert np.array_equal(meta.cut,meta.absent|meta.partial)
    if part=="test":
        assert (meta.absent.sum(),meta.partial.sum())==(126,8)
    keep=np.ones(len(frame),dtype=bool) if part=="test" else ~meta.cut.to_numpy()
    data={}
    for name,v in views.items():
        meta[name+"_input"]=group(v)
        s=np.full((len(v),512),tok.pad_token_id,dtype=np.int64)
        m=np.zeros_like(s)
        for i,y in enumerate(v):
            seq=[tok.cls_token_id]+y+[tok.sep_token_id]
            s[i,:len(seq)]=seq
            m[i,:len(seq)]=1
        data[name]=(s[keep],m[keep])
        if name!="right":
            assert np.array_equal(data[name][1],data["right"][1])
            assert np.array_equal(data[name][0][~meta.cut],data["right"][0][~meta.cut])
    if part=="test":
        # Match the library's default right truncation and fixed padding exactly.
        full=("Question: "+frame.interview_question+"\n\nAnswer: "+frame.text_b+"\n\nSubanswer: "+frame.text_a)
        ref=tok(full.tolist(),truncation=True,max_length=512,padding="max_length",verbose=False)
        assert np.array_equal(ref["input_ids"],data["right"][0])
        assert np.array_equal(ref["attention_mask"],data["right"][1])
    return meta,frame.loc[keep].reset_index(drop=True),data

def make(tok,save=False):
    jobs={}
    sig={}
    for part in SIZES:
        df=load_split("qevasion_"+part)
        meta,t,data=inputs(df,part,tok)
        jobs[part]=t,data
        sig[part]={k:hashlib.sha256(x.tobytes()+m.tobytes()).hexdigest() for k,(x,m) in data.items()}
        if save:
            HOME.mkdir(exist_ok=True,parents=True)
            meta.to_csv(HOME/(part+".csv"),index=False)
            log(f"{part}: n={len(df)} retained={len(t)} long={meta.cut.sum()} "
                f"subquestion hidden={meta.absent.sum()} partial={meta.partial.sum()}")
            if part=="test":
                for nm in PARTS:
                    stats=meta.assign(gold=df.label).groupby(nm+"_input").gold
                    print(nm,"unique vectors",stats.ngroups,"conflicts",int(stats.nunique().gt(1).sum()),
                          "rows with conflicts",int(stats.transform("nunique").gt(1).sum()))
        else:
            pd.testing.assert_frame_equal(meta,pd.read_csv(HOME/(part+".csv")))
    if save:save_json(sig,HOME/"fingerprints.json")
    else:assert sig==json.loads((HOME/"fingerprints.json").read_text())
    return jobs,sig

def update_steps(model,optimizer,tx,tm,train_y,order,accumulation,on_progress=None):
    """Exactly the same sequence of singleton forwards. Average the last group by its size."""
    import torch
    if accumulation not in (1,16):
        raise ValueError("Use 1 or 16")
    total=torch.zeros((),device=tx.device)
    sizes=[]
    def state():
        if tx.is_cuda:return torch.cuda.get_rng_state(tx.device)
        return torch.get_rng_state()
    model.train()
    for begin in range(0,len(order),accumulation):
        size=min(accumulation,len(order)-begin)
        optimizer.zero_grad(set_to_none=True)
        for j in range(begin,begin+size):
            i=int(order[j])
            step=slice(i,i+1)
            loss=model(input_ids=tx[step],attention_mask=tm[step],labels=train_y[step]).loss
            (loss if size==1 else loss/size).backward()
            total+=loss.detach()
            if j==199 and on_progress is not None:
                on_progress(total.item()/200)
        before=state() if accumulation>1 else None
        optimizer.step()
        if before is not None:assert torch.equal(before,state()),"optimizer unexpectedly drew random numbers"
        sizes.append(size)
    assert torch.isfinite(total)
    optimizer.zero_grad(set_to_none=True)
    return total.item(),len(sizes),sizes

def train(tok,mode,seed,accumulation=1):
    import torch
    from transformers import RobertaForSequenceClassification
    start=time.monotonic()
    assert torch.cuda.is_available()
    tasks,signatures=make(tok)
    set_seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.reset_peak_memory_stats()
    tag=f"{mode}_s{seed}"
    outname="origin" if accumulation==1 else "accum"
    dest=HOME.parent/outname/tag
    if (dest/"run.json").exists():
        raise FileExistsError(f"Completed run in {dest}. Use a separate working directory.")
    dest.mkdir(exist_ok=True,parents=True)
    model_name=CFG["roberta"]["model_name"]
    names=CLARITY if mode=="clarity" else EVASION
    model=pretrained(RobertaForSequenceClassification, model_name,num_labels=len(names)).cuda()
    primary=hashlib.sha256(b"".join(x.detach().cpu().numpy().tobytes() for x in model.classifier.parameters())).hexdigest()
    assert all(v.dtype==torch.float32 for v in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,eps=1e-6,weight_decay=0.,fused=True)
    frame={k:x[0] for k,x in tasks.items()}
    data={k:{name:(torch.as_tensor(x,device="cuda"),torch.as_tensor(m,device="cuda"))
          for name,(x,m) in pack.items()} for k,(_,pack) in tasks.items()}
    y={k:(d.clarity_gold if mode=="clarity" else d.evasion_gold).map(names.index).to_numpy(dtype=np.int64)
       for k,d in frame.items()}
    train_y=torch.as_tensor(y["train"],device="cuda")
    record=dict(seed=seed,mode=mode,labels=names,signatures=signatures,initial_head=primary,
                model=model_name,revision=model.config._commit_hash,torch_version=str(torch.__version__),
                n_params=sum(v.numel() for v in model.parameters()),lr=1e-5,epsilon=1e-6,weight_decay=0.,
                epochs=5,train_batch=1,eval_batch=16,precision="fp32",device=torch.cuda.get_device_name(),
                sizes={k:len(x) for k,x in frame.items()},history=[],test={})
    reference=None
    def state_hash(state):
        return hashlib.sha256(state.numpy().tobytes()).hexdigest()
    if accumulation==16:
        record.update(rng_cpu_initial=state_hash(torch.get_rng_state()),rng_cuda_initial=state_hash(torch.cuda.get_rng_state()))
        reference=json.loads((HOME/tag/"run.json").read_text())
        for k in ("seed","mode","labels","signatures","initial_head","model","revision","n_params",
                  "lr","epsilon","weight_decay","epochs","train_batch","eval_batch","precision","sizes","device","torch_version"):
            assert record[k]==reference[k],k
        record.update(effective_batch=16,accumulation=16,optimizer_rng_checked=True)
    @torch.inference_mode()
    def infer(split,view,path):
        model.eval()
        x,m=data[split][view]
        out=[]
        for i in range(0,len(x),16):
            z=model(input_ids=x[i:i+16],attention_mask=m[i:i+16]).logits
            out.append(z.softmax(-1))
        p=torch.cat(out).cpu().numpy().astype(float)
        assert np.isfinite(p).all()
        u=p.argmax(1)
        result=pd.DataFrame(dict(id=frame[split].uid,gold=np.asarray(names)[y[split]],
                       prediction=np.asarray(names)[u],probability=[json.dumps(g.tolist(),separators=(",",":")) for g in p],
                       **{"p_"+lab:p[:,i] for i,lab in enumerate(names)}))
        result.to_csv(path,index=False,float_format="%.17g")
        return metrics(y[split],u,names)
    log(f"{tag}: {record['sizes']} FP32, microbatch=1, accumulate={accumulation}, 5 fixed epochs")
    tx,tm=data["train"]["right"]
    for ep in range(1,6):
        t=time.monotonic()
        order=np.random.default_rng([seed,ep]).permutation(len(tx))
        def progress(mean):
            log(f"{tag} first 200 examples, mean loss={mean:.5f}, elapsed {time.monotonic()-t:.1f}s")
        extra={}
        if reference is not None:
            assert reference["history"][ep-1]["order"]==hashlib.sha256(order.tobytes()).hexdigest()
            extra["rng_before"]=state_hash(torch.cuda.get_rng_state())
            extra["cpu_before"]=state_hash(torch.get_rng_state())
        total,updates,sizes=update_steps(model,optimizer,tx,tm,train_y,order,accumulation,progress if ep==1 else None)
        if reference is not None:
            assert sizes==[16]*115+[3] and updates==116
            extra.update(examples=len(order),sizes=sizes,rng_after=state_hash(torch.cuda.get_rng_state()),
                         cpu_after=state_hash(torch.get_rng_state()))
        val=infer("val","right",dest/f"val_{ep}.csv")
        record["history"].append(dict(epoch=ep,train_loss=total/len(tx),validation=val,steps=updates,**extra,
                                 order=hashlib.sha256(order.tobytes()).hexdigest(),seconds=time.monotonic()-t))
        save_json(record,dest/"progress.json")
        log(f"{tag} epoch {ep} train={total/len(tx):.5f} val={val['macro_f1']:.4f}, {time.monotonic()-t:.1f}s")
    del optimizer
    scratch=Path(ROOT)/"scratch"/outname/tag
    scratch.mkdir(exist_ok=True,parents=True)
    torch.save(model.state_dict(),scratch/"last.pt")
    for part in PARTS:
        record["test"][part]=infer("test",part,dest/f"test_{part}.csv")
    record.update(wall_sec=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    save_json(record,dest/"run.json")
    log(f"{tag} fixed epoch=5 elapsed={record['wall_sec']:.2f}s peak={record['peak_mib']:.1f} MiB")

def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check",*MODES])
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--accumulation",type=int,default=1,choices=[1,16])
    args=p.parse_args()
    name=os.getenv("TEST_TOKENIZER",CFG["roberta"]["model_name"]) if args.mode=="check" else CFG["roberta"]["model_name"]
    tok=pretrained(AutoTokenizer, name,local_files_only=True)
    if args.mode=="check":make(tok,save=True)
    else:
        assert args.seed is not None
        train(tok,args.mode,args.seed,args.accumulation)
if __name__=="__main__":main()
