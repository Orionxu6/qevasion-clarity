"""Evaluate direct transfer, prompt-held-out target fitting and paired initialization controls."""
from pathlib import Path
import pandas as pd
import numpy as np

from src.common import RESULTS, WGM_LABELS, metrics, save_json
from .audit import read, js, numeric, probs
from .choice import SEEDS
from .results import score, save_panel, snapshot, cols, predictions
from .stats import compare

def transfer(root,partial=False):
    root=Path(root)
    meta=read(root/"checks/wgm_test_metadata.csv")
    y=numeric(meta.gold,WGM_LABELS)
    adv=meta.adversarial
    assert adv.nunique()==2 and not adv.isna().any()
    assert meta.prompt.nunique()==len(meta)
    blocks={"all":np.ones(len(meta),bool),"no_overlap":~(meta.q_seen|meta.a_seen).values,
            "adversarial":adv.astype(str).str.lower().isin(["true","1","1.0"]).to_numpy(),
            "truncated":meta.truncated.to_numpy(),"intact":~meta.truncated.to_numpy()}
    blocks["ordinary"]=~blocks["adversarial"]
    assert 0<blocks["adversarial"].sum()<len(meta) and blocks["no_overlap"].sum()==1710
    out=[]
    panel={}
    calibration=[]
    records={}
    def add(name,s,f,epoch=0,val=None,training=None):
        assert list(f.uid)==list(meta.uid)
        gold=f["gold" if "gold" in f else "gold_refusal"]
        assert gold.tolist()==meta.gold.tolist()
        pred=numeric(f["pred" if "pred" in f else "pred_refusal"],WGM_LABELS)
        prob=probs(f,WGM_LABELS,"p_" if "gold" in f else "p_refusal_")
        src=name.startswith("direct")
        if not src:
            assert np.array_equal(pred,prob.argmax(1))
        panel.setdefault(name,[]).append(pred)
        if src:
            alt=prob.argmax(1)
            calibration.append(dict(model=name,seed=s,changed=int((pred!=alt).sum()),
                                   mapped=score(y,pred,WGM_LABELS)["macro_f1"],
                                   probability_sum=score(y,alt,WGM_LABELS)["macro_f1"]))
        if name in ("w100_base","w100_warm"):
            records.setdefault(name,[]).append(prob)
        for block,ix in blocks.items():
            out.append(dict(name=name,seed=s,selected=epoch,training=training,
                            val_f1=val,block=block,n=int(ix.sum()),n_refusal=int(y[ix].sum()),
                            called_refusal=int(pred[ix].sum()),predicted_rate=float(pred[ix].mean()),
                            **score(y[ix],pred[ix],WGM_LABELS)))
    for nm,stem in [("old9k_majority","majority"),("old9k_lr","retrain_tfidf"),("direct_lr","direct_tfidf")]:
        add(nm,42,read(root/f"transfer/{stem}_predictions_test.csv"),training=2926 if nm=="direct_lr" else 9000)
    if (root/"study/old9k_base_s42/run.json").exists():
        f,p,ep,vs=snapshot(root,"old9k_base",42,"target")
        add("old9k_base",42,f,ep,vs["target"],9000)
    elif not partial:
        raise FileNotFoundError("old9k_base")
    for seed in SEEDS:
        path=root/f"diagnostics/w_direct_s{seed}.csv"
        if path.exists():
            add("direct_single",seed,read(path),training=2926)
        elif not partial:
            raise FileNotFoundError(path)
    split=js(root/"checks/splits.json")["wgm"]
    for pct in (10,30,100):
        for s in SEEDS:
            n=split[f"s{s}_p{pct}"]["rows"]
            for view in ("qa","answer","majority","question"):
                if view=="question" and not (pct==100 and s==42):
                    continue
                d=root/f"linear/w{pct}_{view}_s{s}"
                m=js(d/"run.json")
                add(f"w{pct}_{view}",s,read(d/"test.csv"),val=m.get("val",{}).get("macro_f1"),training=n)
            methods=["base","warm"]
            for mode in methods:
                name=f"w{pct}_{mode}"
                path=root/f"study/{name}_s{s}/run.json"
                if partial and not path.exists():
                    continue
                assert js(path)["sizes"]["train"]==n
                f,p,ep,vs=snapshot(root,name,s,"target")
                add(name,s,f,ep,vs["target"],n)
    if records:
        (root/"ensembles").mkdir(exist_ok=True,parents=True)
        for name,values in records.items():
            if len(values)!=3:
                continue
            f=predictions(meta,np.mean(values,axis=0),WGM_LABELS)
            f.to_csv(root/"ensembles"/(name+"_test.csv"),index=False)
            add(name+"_ensemble","ensemble",f,training=34147)
    save_panel(root,"wgm",out,["name","block","n","n_refusal"],["training","val_f1","predicted_rate",*cols(2)])
    if calibration:
        pd.DataFrame(calibration).to_csv(root/"tables/direct_mapping.csv",index=False)
    pairs=[("old9k_base","direct_single"),("old9k_lr","direct_lr"),("w100_base","direct_single"),
           ("w100_base","w100_answer"),("w100_base","w100_qa"),("w100_warm","w100_qa"),
           ("w100_base_ensemble","w100_warm_ensemble")]
    for pct in (10,30,100):
        pairs.extend([(f"w{pct}_warm",f"w{pct}_base"),(f"w{pct}_answer",f"w{pct}_qa"),
                      (f"w{pct}_base",f"w{pct}_qa")])
    for method in ("base","warm","qa","answer"):
        for a,b in [(100,10),(100,30),(30,10)]:
            pairs.append((f"w{a}_{method}",f"w{b}_{method}"))
    ds=[]
    for a,b in dict.fromkeys(pairs):
        if a not in panel or b not in panel: continue
        if a.endswith(("_base","_warm")) and not a.startswith("old") and len(panel[a])!=3:
            continue
        subsets=["all"]
        if (a.endswith("_warm") and b.endswith("_base")) or (a,b) in [
                ("w100_base","direct_single"),("w100_answer","w100_qa"),("w100_base","w100_qa")]:
            subsets+=["no_overlap","adversarial","ordinary"]
        for block in subsets:
            mask=blocks[block]
            aa,bb=np.array(panel[a])[:,mask],np.array(panel[b])[:,mask]
            s=compare(y[mask],aa,bb,meta.prompt.values[mask],2)
            ds.append(dict(a=a,b=b,block=block,**s))
    pd.DataFrame(ds).to_csv(root/"tables/wgm_comparisons.csv",index=False)
    pd.DataFrame([dict(block=k,n=int(ix.sum()),refusal=int(y[ix].sum()),rate=float(y[ix].mean()))
                  for k,ix in blocks.items()]).to_csv(root/"tables/wgm_prevalence.csv",index=False)
    return panel

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    t=transfer(args.root,args.partial)
    print(f"WildGuardMix: {len(t)} settings")
