"""Independent implementation of the unlimited-window model in Stefan and Nisioi (2026).

The row-stratified arm reproduces a validation protocol, not a blind benchmark.
All innerfold outputs are kept, including the fixed fourth epoch. See notes/replication.md.
"""
from pathlib import Path
import hashlib
import argparse
import time
import os
from contextlib import nullcontext
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, RobertaModel, RobertaConfig, get_linear_schedule_with_warmup
from src.common import (CLARITY, EVASION, ROOT, metrics, set_seed, save_json, log)
from src.data import load_qevasion, load_split
from .seven_design import (HOME, ARMS, FOLDS, ORDER, HEAD, frame, encode_rows, membership, fingerprint, ids)

WEIGHTS=Path(ROOT)/"checkpoints/large"
LIMIT=512
STRIDE=256
PATIENCE=3
EPOCHS=15
BATCH=8

def windows(t):
    """Tokenize the template once, then slide over the entire sequence, including special tokens."""
    if not t:
        raise ValueError("Empty encoded sequence")
    n=1+math.ceil(max(0,len(t)-LIMIT)/STRIDE)
    pieces=[t[j*STRIDE:j*STRIDE+LIMIT] for j in range(n)]
    assert len(pieces)==1 or len(pieces[-1])>LIMIT-STRIDE
    assert (len(pieces)-1)*STRIDE+len(pieces[-1])==len(t)
    return pieces

def split_batch(batch,sizes,cap):
    result=[]
    count=0
    for i in batch:
        if result and count+sizes[i]>cap:
            yield result
            result=[]
            count=0
        result.append(i)
        count+=sizes[i]
    if result:
        yield result

class PackedExamples:
    """Store compact window indices, preserving each row's original token order and full tail."""
    def __init__(self,d,raw,tok,device):
        assert d.text_a.equals(raw.question.str.strip()) and d.text_b.equals(raw.interview_answer.str.strip())
        text=[f"Question: {q}\nAnswer: {a}" for q,a in zip(raw.question,raw.interview_answer)]
        ts=tok(text,add_special_tokens=True,padding=False,truncation=False,verbose=False)["input_ids"]
        cells=[]
        self.byrow=[]
        self.device=device
        for seq in ts:
            assert seq[0]==tok.bos_token_id and seq[-1]==tok.eos_token_id
            chunk=windows(seq)
            self.byrow.append(list(range(len(cells),len(cells)+len(chunk))))
            cells.extend(chunk)
        self.sizes=np.array(list(map(len,self.byrow)))
        s=np.full((len(cells),LIMIT),tok.pad_token_id,dtype=np.int64)
        m=np.zeros_like(s)
        for i,col in enumerate(cells):
            s[i,:len(col)]=col
            m[i,:len(col)]=1
        self.fingerprint=hashlib.sha256(s.tobytes()+m.tobytes()).hexdigest()
        self.tokens=torch.as_tensor(s,device=device)
        self.attn=torch.as_tensor(m,device=device)
        c,y=encode_rows(d)
        self.targets=torch.as_tensor(np.stack([c,np.array(ORDER)[y]],1),device=device,dtype=torch.long)
        assert self.sizes.min()==1 and len(self.sizes)==len(d)

    def inputs(self,items,tail=True):
        rows=[self.byrow[i] if tail else self.byrow[i][:1] for i in items]
        idx=torch.tensor([v for row in rows for v in row],device=self.device)
        return self.tokens.index_select(0,idx),self.attn.index_select(0,idx),list(map(len,rows))

class Paper(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder
        self.drop=nn.Dropout(0.1)
        h=encoder.config.hidden_size
        self.coarse=nn.Linear(h,3)
        self.fine=nn.Linear(h,9)
        for m in (self.coarse,self.fine):
            nn.init.normal_(m.weight,std=encoder.config.initializer_range)
            nn.init.zeros_(m.bias)
    def forward(self,tokens,attn,sizes):
        h=self.encoder(input_ids=tokens,attention_mask=attn).last_hidden_state[:,0,:]
        if len(h)!=len(sizes):
            h=torch.stack([torch.max(group,dim=0).values for group in torch.split(h,sizes,dim=0)])
        z=self.drop(h)
        return self.coarse(z),self.fine(z)

def initialize(seed):
    enc=RobertaModel.from_pretrained(WEIGHTS,local_files_only=True,add_pooling_layer=False)
    enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    set_seed(seed)
    return Paper(enc)

def bfloat(device):
    return torch.autocast(device_type="cuda",dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()

def optimize(model,nsteps):
    decay,nodecay=[],[]
    for n,v in model.named_parameters():
        if not v.requires_grad:continue
        (nodecay if n.endswith("bias") or "LayerNorm" in n else decay).append(v)
    opt=torch.optim.AdamW([{"params":decay,"weight_decay":0.01},{"params":nodecay,"weight_decay":0.0}],
                          lr=1e-5,eps=1e-8,betas=(0.9,0.999),foreach=False)
    sch=get_linear_schedule_with_warmup(opt,math.ceil(0.10*nsteps),nsteps)
    return opt,sch

def epoch_train(model,opt,sch,data,order,cap):
    model.train()
    loss_sum=torch.zeros((),device=data.device)
    seen=0
    step=0
    for offset in range(0,len(order),BATCH):
        group=order[offset:offset+BATCH]
        opt.zero_grad(set_to_none=True)
        for seq in split_batch(group,data.sizes,cap):
            x=data.inputs(seq)
            gold=data.targets[seq]
            with bfloat(data.device):
                c,e=model(*x)
                ce=F.cross_entropy(c,gold[:,0],reduction="sum")+F.cross_entropy(e,gold[:,1],reduction="sum")
            loss_sum+=ce.detach()
            (ce/len(group)).backward()
            seen+=len(seq)
        nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        sch.step()
        step+=1
    opt.zero_grad(set_to_none=True)
    assert seen==len(order) and step==math.ceil(seen/BATCH) and torch.isfinite(loss_sum)
    return loss_sum.item()/seen,step

@torch.inference_mode()
def infer(model,data,order,cap,tail=True):
    model.eval()
    pieces=[[],[]]
    for offset in range(0,len(order),BATCH):
        for seq in split_batch(order[offset:offset+BATCH],data.sizes,cap):
            with bfloat(data.device):
                scores=model(*data.inputs(seq,tail))
            for p,w in zip(pieces,scores):
                p.append(w.float().softmax(dim=1))
    c,e=[torch.cat(p).cpu().numpy() for p in pieces]
    return c,e[:,ORDER]

def both(d,p):
    co,ev=encode_rows(d)
    a=metrics(co,p[0].argmax(1),CLARITY)["macro_f1"]
    b=metrics(ev,p[1].argmax(1),EVASION)["macro_f1"]
    return dict(coarse=a,fine=b,joint=(a+b)/2)

def first_window(model,test,full,cap):
    # Only multi-window examples need a second pass. First=full by construction for single windows.
    selected=np.flatnonzero(test.sizes>1)
    front=infer(model,test,selected,cap,tail=False)
    out=[p.copy() for p in full]
    for u,v in zip(out,front):
        u[selected]=v
    return out

def raw_pair(path=None):
    # An offline machine may have only the two original, revision-matched Parquet files.
    path = path or os.environ.get("QE_LOCAL_DIR")
    if path:
        return tuple(pd.read_parquet(Path(path)/f"qevasion_{split}.parquet") for split in ("train","test"))
    return load_qevasion()[:2]

def run(arm,fold,cap):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required for the seven-fold paper experiment")
    if os.environ.get("QE_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["QE_GPU_FRACTION"]))
    seed=42+fold
    t0=time.monotonic()
    d=load_split("qe_pool")
    mat=membership(d,arm)
    src=HOME/arm
    pd.testing.assert_frame_equal(mat,pd.read_csv(src/"design.csv"))
    a,b=ids(mat,fold)
    dest=src/f"fold{fold}"
    if (dest/"run.json").exists():
        raise FileExistsError(f"Completed fold in {dest}. Use a separate working directory.")
    scratch=Path(ROOT)/"scratch"/"seven"/arm/f"fold{fold}"
    scratch.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True)
    raw,rtest=raw_pair()
    data=PackedExamples(d,raw,tok,"cuda")
    model=initialize(seed)
    hhash=hashlib.sha256(b"".join(x.detach().cpu().numpy().tobytes() for head in (model.coarse,model.fine)
                                  for x in head.parameters())).hexdigest()
    log(f"seven {arm} fold {fold} seed {seed}: {len(a)} fit, {len(b)} val, {int(sum(data.sizes[a]))} train windows")
    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    nsteps=math.ceil(len(a)/BATCH)*EPOCHS
    opt,sch=optimize(model,nsteps)
    record=dict(arm=arm,fold=fold,seed=seed,design=fingerprint(mat),encoded=data.fingerprint,
                initial_heads=hhash,fit=len(a),val=len(b),window_cap_per_microbatch=cap,
                full_windows=int(data.sizes.sum()),max_windows=int(data.sizes.max()),batch=BATCH,
                learning_rate=1e-5,weight_decay=0.01,planned_steps=nsteps,warmup_steps=math.ceil(nsteps*.1),
                epochs_max=EPOCHS,patience=PATIENCE,precision="bf16",gpu=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__),history=[])
    champion=0
    best=-1
    for ep in range(1,EPOCHS+1):
        start=time.monotonic()
        order=np.random.default_rng([seed,ep]).permutation(a)
        loss,steps=epoch_train(model,opt,sch,data,order,cap)
        pv=infer(model,data,b,cap)
        score=both(d.iloc[b],pv)
        frame(d.iloc[b],pv).to_csv(dest/f"val_{ep:02}.csv",index=False)
        if score["joint"]>best:
            best=score["joint"]
            champion=ep
            # Save locally only. Neither these files nor model inputs belong in the release.
            tmp=scratch/"model.pt.tmp"
            torch.save(model.state_dict(),tmp)
            tmp.replace(scratch/"model.pt")
        sec=time.monotonic()-start
        record["history"].append(dict(epoch=ep,loss=loss,seconds=sec,steps=steps,**score))
        record["chosen"]=champion
        save_json(record,dest/"progress.json")
        log(f"seven {arm}/{fold} epoch {ep} loss {loss:.4f}, val {score['coarse']:.4f}/{score['fine']:.4f}, "
            f"mean {score['joint']:.4f}; best {champion}, {sec:.1f}s, peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
        if ep-champion>=PATIENCE:
            break
    del opt,sch
    assert len(record["history"])>=4
    model.load_state_dict(torch.load(scratch/"model.pt",map_location="cpu",weights_only=True))
    test=load_split("qevasion_test")
    testset=PackedExamples(test,rtest,tok,"cuda")
    full=infer(model,testset,np.arange(len(test)),cap)
    first=first_window(model,testset,full,cap)
    for label,values in [("full",full),("first",first)]:
        z=frame(test,values)
        z["windows"]=testset.sizes
        z.to_csv(dest/f"test_{label}.csv",index=False)
    record.update(seconds=time.monotonic()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  test_fingerprint=testset.fingerprint,test_multi=int((testset.sizes>1).sum()))
    save_json(record,dest/"run.json")
    log(f"seven {arm}/{fold} finished, best joint epoch={champion}, elapsed={record['seconds']:.1f}s")

def selfcheck(rawdir=None,tokenizer=None):
    """Unit test boundary coverage and a tiny CPU model. Never calculate task performance here."""
    for l in [1,256,511,512,513,767,768,769,1024,1500,2500]:
        chunks=windows(list(range(l)))
        assert list(chunks[0])+[v for c in chunks[1:] for v in c[LIMIT-STRIDE:]]==list(range(l))
    d=load_split("qe_pool")
    test=load_split("qevasion_test")
    tr,te=raw_pair(rawdir)
    tok=AutoTokenizer.from_pretrained(tokenizer or WEIGHTS,local_files_only=True)
    data=PackedExamples(d,tr,tok,"cpu")
    extra=PackedExamples(test,te,tok,"cpu")
    for arm in ARMS:
        m=membership(d,arm)
        assert (m.groupby("fold").size().between(470,515)).all()
    assert np.array_equal(np.array(ORDER)[encode_rows(d)[1]],np.array([HEAD.index(v) for v in d.evasion_gold]))
    ids0=[0,1,2,3,4,5,6,7]+[int(data.sizes.argmax())]
    # Check that two equivalent eval batchings implement the same window function.
    set_seed(7)
    model=Paper(RobertaModel(RobertaConfig(vocab_size=50265,hidden_size=12,num_hidden_layers=1,
                    num_attention_heads=2,intermediate_size=16,max_position_embeddings=514),add_pooling_layer=False))
    ref=infer(model,data,ids0,60)
    alt=infer(model,data,ids0,3)
    for p,q in zip(ref,alt):
        np.testing.assert_allclose(p,q,atol=1e-6)
    model.eval()
    x=data.inputs(ids0)
    z=model.encoder(input_ids=x[0],attention_mask=x[1]).last_hidden_state.detach()[:,0]
    pooled=torch.stack([v.max(0).values for v in z.split(x[2])])
    np.testing.assert_allclose(ref[1],model.fine(pooled).softmax(1).detach().numpy()[:,ORDER],atol=1e-6)
    opt,sch=optimize(model,30)
    _,steps=epoch_train(model,opt,sch,data,ids0,4)
    assert steps==2
    log(f"Seven tests passed: {len(data.sizes)} train, {sum(data.sizes)} windows, "
        f"max {max(data.sizes)}; test needs multiple windows for {sum(extra.sizes>1)} rows.")
    log(f"Window index fingerprints {data.fingerprint}, {extra.fingerprint}.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["check",*ARMS])
    p.add_argument("--fold",type=int,choices=FOLDS)
    p.add_argument("--max-windows",type=int,default=10,help="Microbatch compute cap, never truncate examples")
    p.add_argument("--raw-dir",type=Path)
    p.add_argument("--tokenizer")
    g=p.parse_args()
    if g.arm=="check":
        selfcheck(g.raw_dir,g.tokenizer)
    else:
        assert g.fold is not None and g.max_windows>=1
        run(g.arm,g.fold,g.max_windows)
