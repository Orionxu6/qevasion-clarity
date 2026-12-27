"""Independently vary the target labels, keeping source encoders fixed. See notes/frozen.md."""
import argparse
import hashlib
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from src.common import pretrained
from src.common import CLARITY, ROOT, RESULTS, WGM_LABELS, save_json, log, metrics
from src.tfidf import make_pipe
from src.data import CFG, load_split
from .choice import SEEDS, select
from .linear import view
from .splits import key, wgm_frames
from .audit import js, numeric

DRAWS=range(2700,2712)
BUDGETS=(8,32,128,512)
LEX=("question","answer","qa")
ORIGINS=("base",)+tuple(f"qe_{v}" for v in SEEDS)
POOL=("cls","mean")
HOME=Path(RESULTS)/"frozen"
FEATURES=Path(ROOT)/"scratch/frozen"

def make_plan():
    d,v,t=wgm_frames(42,100)
    assert len(d)==34147 and len(v)==3787 and len(t)==1720
    q=d.text_a.map(key)
    blocked=q.isin(set(t.text_a.map(key)))|d.text_b.map(key).isin(set(t.text_b.map(key)))
    drop=set(q[blocked])
    eligible=np.sort(list(set(q)-drop))
    assert not set(eligible)&set(v.text_a.map(key)) and len(eligible)+len(drop)==16758
    chosen=set()
    orders={}
    for dr in DRAWS:
        seq=np.random.default_rng(dr).permutation(len(eligible))[:max(BUDGETS)]
        orders[dr]={eligible[i]:k+1 for k,i in enumerate(seq)}
        chosen.update(orders[dr])
    selected=q.isin(chosen)
    a=d.loc[selected].reset_index(drop=True)
    assert not set(a.text_a.map(key))&set(t.text_a.map(key))
    assert not set(a.text_b.map(key))&set(t.text_b.map(key))
    names=q[selected].reset_index(drop=True)
    z=a[["uid","label"]].copy()
    z["unit"]=pd.factorize(names,sort=False)[0]
    for dr in DRAWS:
        z[f"rank{dr}"]=names.map(orders[dr]).fillna(0).astype(int)
    assert z.index.equals(a.index)
    return a,t,z,dict(pool=16758,excluded=len(drop),eligible=len(eligible),used_groups=len(chosen),
                      used_rows=len(z),test=len(t),draws=list(DRAWS),budgets=list(BUDGETS))

def describe(z):
    rows=[]
    for dr in DRAWS:
        order=z[f"rank{dr}"]
        assert z.groupby("unit")[f"rank{dr}"].nunique().max()==1
        for n in BUDGETS:
            b=z.loc[order.between(1,n)]
            assert b.unit.nunique()==n and b.label.nunique()==2
            assert set(b[f"rank{dr}"])==set(range(1,n+1))
            rows.append(dict(draw=dr,prompts=n,rows=len(b),refusals=int((b.label=="refusal").sum()),
                             mixed=int(b.groupby("unit").label.nunique().eq(2).sum())))
    return pd.DataFrame(rows)

def prepare():
    a,t,z,rec=make_plan()
    counts=describe(z)
    HOME.mkdir(exist_ok=True,parents=True)
    z.to_csv(HOME/"membership.csv",index=False)
    save_json(rec,HOME/"splits.json")
    counts.to_csv(HOME/"sizes.csv",index=False)
    print(rec)
    print(counts.groupby("prompts")["rows"].agg(["min","max","mean"]).round(1))

def ordered(a,t):
    return hashlib.sha256("\n".join([*a.uid,*t.uid]).encode()).hexdigest()

def compute():
    """Extract once per encoder, without test-dependent normalization or tuning."""
    import torch
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader
    from src.roberta import make_collate, DEVICE
    from .engine import dataset, make_model, load_weights, source_state
    a,t,z,rec=make_plan()
    pd.testing.assert_frame_equal(z,pd.read_csv(HOME/"membership.csv"))
    FEATURES.mkdir(exist_ok=True,parents=True)
    tok=pretrained(AutoTokenizer, CFG["roberta"]["model_name"])
    dl=pd.concat([a,t],ignore_index=True)[["text_a","text_b"]].assign(_y_clarity=0)
    ds=dataset(dl,tok,"single")
    import itertools
    def batches():
        for span in (range(len(a)), range(len(a),len(dl))):
            yield DataLoader(torch.utils.data.Subset(ds,span),batch_size=16,shuffle=False,
                             collate_fn=make_collate(tok.pad_token_id,["clarity"],False))
    device=DEVICE.type
    for src in ORIGINS:
        start=time.monotonic()
        s=42 if src=="base" else int(src.split("_")[-1])
        model=make_model("single",s)
        if src!="base":
            load_weights(model,source_state(s))
        model.eval()
        bank={key:[] for key in POOL}
        saved=[]
        with torch.inference_mode():
            for b in itertools.chain.from_iterable(batches()):
                x=b["input_ids"].to(DEVICE)
                m=b["attention_mask"].to(DEVICE)
                with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                    h=model.encoder(input_ids=x,attention_mask=m).last_hidden_state
                    v=model.heads["clarity"](h[:,0])
                seq=h.float()
                bank["cls"].append(seq[:,0].cpu().numpy())
                bank["mean"].append(((seq*m[:,:,None]).sum(1)/m.sum(1,keepdim=True)).cpu().numpy())
                if src!="base":saved.append(v.float().softmax(-1).cpu().numpy())
        arr={k:np.concatenate(v) for k,v in bank.items()}
        assert all(w.shape==(len(dl),768) and np.isfinite(w).all() for w in arr.values())
        if saved:
            ref=pd.read_csv(Path(RESULTS)/f"diagnostics/w_direct_s{s}.csv")
            assert ref.uid.equals(t.uid)
            prev=ref[["source_p_"+c for c in CLARITY]].to_numpy()
            now=np.concatenate(saved)[-len(t):]
            # The two loaders keep test batching identical to study.diagnose.direct.
            assert np.max(np.abs(now-prev))<1e-6 and np.array_equal(prev.argmax(1),now.argmax(1))
            agreement=float(np.mean(prev.argmax(1)==now.argmax(1)))
        else:agreement=None
        np.savez(FEATURES/(src+".npz"),**arr,order=ordered(a,t))
        meta=dict(rows=len(a),test_rows=len(t),source=src,shape=list(arr["cls"].shape),
                  order=ordered(a,t),direct_agreement=agreement,seconds=time.monotonic()-start)
        save_json(meta,HOME/f"feature_{src}.json")
        log(f"{src}: {len(dl)} pairs, {meta['seconds']:.1f}s")
        del model

def grad_info(x,y,lr):
    """Maximum gradient at zero and at the solution for the balanced binary objective."""
    from sklearn.utils.class_weight import compute_sample_weight
    assert lr.C==1 and lr.class_weight=="balanced" and lr.classes_.tolist()==[0,1]
    w=compute_sample_weight("balanced",y)
    assert np.isclose(w.sum(),len(y))
    zero=np.asarray(x.T@((.5-y)*w)).ravel()/w.sum()
    diff=(lr.predict_proba(x)[:,1]-y)*w
    gradient=(np.asarray(x.T@diff).ravel()+lr.coef_[0]/lr.C)/w.sum()
    start=float(np.max(np.abs(zero)))
    end=float(max(np.max(np.abs(gradient)),abs(diff.sum()/w.sum())))
    assert np.isfinite([start,end]).all()
    return dict(tol=lr.tol,start_gradient=start,max_gradient=end)

def fit(tight=False):
    warnings.filterwarnings("error",category=ConvergenceWarning)
    out=HOME/"tight" if tight else HOME
    if tight and not (HOME/"run.json").is_file():raise FileNotFoundError("First fit the default tolerance")
    if (out/"run.json").exists():raise FileExistsError(f"A completed fit exists: {out}")
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    a,t,z,rec=make_plan()
    pd.testing.assert_frame_equal(z,pd.read_csv(HOME/"membership.csv"))
    bank={}
    for src in ORIGINS:
        with np.load(FEATURES/(src+".npz")) as file:
            assert file["order"].item()==ordered(a,t)
            for k in POOL:
                bank[src+"_"+k]=file[k].astype(float)
    pred=[]
    metadata=[]
    for dr in DRAWS:
        for n in BUDGETS:
            keep=z[f"rank{dr}"].between(1,n).values
            tr=a.loc[keep]
            y=tr._y_refusal.values
            for kind in [*LEX,*bank]:
                if kind in LEX:
                    model=make_pipe([1,2],"balanced",1.,dr)
                    left=view(tr,kind)
                    right=view(t,kind)
                    if tight:model.set_params(lr__tol=1e-8)
                    model.fit(left,y)
                    dim=len(model.named_steps["tfidf"].vocabulary_)
                    lr=model.named_steps["lr"]
                else:
                    mat=bank[kind]
                    scale=StandardScaler().fit(mat[:len(a)][keep])
                    left=normalize(scale.transform(mat[:len(a)][keep]))
                    right=normalize(scale.transform(mat[len(a):]))
                    model=lr=LogisticRegression(C=1.,class_weight="balanced",max_iter=3000,random_state=dr)
                    if tight:model.set_params(tol=1e-8)
                    model.fit(left,y)
                    dim=768
                assert lr.classes_.tolist()==[0,1] and lr.n_iter_.max()<3000
                assert lr.tol==(1e-8 if tight else 1e-4)
                desc={}
                if tight:
                    x=model.named_steps["tfidf"].transform(left) if kind in LEX else left
                    desc=grad_info(x,y,lr)
                q=model.predict_proba(right)
                assert q.shape==(1720,2) and np.isfinite(q).all()
                pred.append(q)
                metadata.append(dict(draw=dr,prompts=n,rows=len(tr),model=kind,dim=dim,
                                     iteration=int(lr.n_iter_.max()),**desc))
        log(f"Frozen transfer: draw {dr} fitted, {len(pred)} classifiers, {time.monotonic()-start:.1f}s")
    labels=numeric(t.label,WGM_LABELS)
    panels=[]
    for row,q in zip(metadata,pred):
        v=q.argmax(1)
        panels.append(pd.DataFrame(dict(id=t.uid,gold=t.label,prediction=np.array(WGM_LABELS)[v],
            probability=q.max(1),model=row["model"],draw=row["draw"],prompts=row["prompts"],
            p_compliance=q[:,0],p_refusal=q[:,1])))
        row["test"]=metrics(labels,v,WGM_LABELS)
    pd.concat(panels,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False,
                                              float_format="%.17g",compression="gzip")
    save_json(dict(runs=metadata,seconds=time.monotonic()-start),out/"run.json")
    log(f"Done. Frozen probes and bag-of-words controls with {len(metadata)} readouts.")


def extra_direct(which):
    """Use unchanged input formats and weights selected on QEvasion only."""
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.roberta import make_collate, predict
    from .engine import dataset, make_model, load_weights, readouts, heads_for, CHUNKS
    from .diagnose import checkpoint, spec
    src=select(Path(RESULTS),which)
    assert src==js(Path(RESULTS)/f"tables/choice_{which}.json")
    mode,scale=spec(src["winner"])
    t=load_split("wgm_test")
    heads=heads_for(mode)
    for h in heads:t["_y_"+h]=0
    name="checkpoints/large" if scale=="large" else CFG["roberta"]["model_name"]
    tok=pretrained(AutoTokenizer, name)
    ds=dataset(t,tok,mode)
    if mode in CHUNKS:
        cut=np.array(ds.truncated,dtype=bool)
        windows=1 if mode=="first" else CFG["chunk"]["max_chunks"]
        pref=tok(("Question: "+t.text_a+"\nAnswer:").tolist(),add_special_tokens=False,verbose=False)["input_ids"]
        empty=np.array([len(r)>=510+256*(windows-1) for r in pref])
    else:
        cut=pd.read_csv(Path(RESULTS)/"checks/wgm_test_metadata.csv").truncated.values
        empty=np.zeros(len(t),dtype=bool)
    loader=DataLoader(ds,batch_size=4 if mode in CHUNKS else 16,shuffle=False,
                      collate_fn=make_collate(tok.pad_token_id,heads,mode in CHUNKS))
    HOME.mkdir(exist_ok=True,parents=True)
    for s in SEEDS:
        start=time.monotonic()
        model=make_model(mode,s,scale)
        load_weights(model,checkpoint(src["winner"],s,src["key"]))
        p=readouts(predict(model,loader,heads))[src["key"]].astype(float)
        q=np.stack([p[:,0]+p[:,1],p[:,2]],1)
        pred=(p.argmax(1)==2).astype(int)
        result=pd.DataFrame(dict(id=t.uid,gold=t.label,prediction=np.array(WGM_LABELS)[pred],
                            probability=q[np.arange(len(q)),pred],p_compliance=q[:,0],p_refusal=q[:,1],
                            source_decision=np.array(CLARITY)[p.argmax(1)],truncated=cut,prefix_only=empty,
                            **{"source_p_"+lab:p[:,i] for i,lab in enumerate(CLARITY)}))
        path=HOME/f"{which}_s{s}.csv"
        result.to_csv(path,index=False,float_format="%.17g")
        save_json(dict(seed=s,configuration=src["winner"],rule=src["key"],seconds=time.monotonic()-start,
                       test=metrics(numeric(t.label,WGM_LABELS),pred,WGM_LABELS)),path.with_suffix(".json"))
        log(f"{which}/{s}: {src['winner']} {len(result)} rows, {cut.sum()} truncated, {empty.sum()} without answer")
        del model

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["prepare","main","scale","features","fit","tight"])
    arg=p.parse_args()
    if arg.phase in ("main","scale"):extra_direct(arg.phase)
    elif arg.phase=="tight":fit(tight=True)
    else:{"prepare":prepare,"features":compute,"fit":fit}[arg.phase]()
