"""Score panels and validation-selected readouts. All metrics use an explicit fixed label list."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.common import CLARITY, EVASION, WGM_LABELS, metrics, save_json
from .audit import read, js, numeric, probs, decode, get_meta, LABS, PARENT
from .choice import SEEDS, PRIMARY, SINGLE_RUNS, write_choice
from .stats import compare, mean_difference

def rows_summary(rows,keys,values):
    df=pd.DataFrame(rows)
    out=[]
    for key,g in df.groupby(keys,sort=False,dropna=False):
        if not isinstance(key,tuple):
            key=(key,)
        item={**dict(zip(keys,key)), "runs":len(g)}
        for name in values:
            if name not in g: continue
            arr=g[name].to_numpy(dtype=float)
            if np.isnan(arr).all():
                continue
            assert np.isfinite(arr).all(), (key,name,arr)
            item[name]=float(np.mean(arr))
            item[name+"_sd"]=float(np.std(arr,ddof=0))
        out.append(item)
    return pd.DataFrame(out)

def score(y,yp,labs=CLARITY):
    m=metrics(y,yp,labs)
    out={"accuracy":m["accuracy"],"macro_f1":m["macro_f1"],
         "macro_p":m["macro_precision"],"macro_r":m["macro_recall"]}
    for j,k in enumerate(labs):
        for a,b in [("p","precision"),("r","recall"),("f1","f1")]:
            out[f"{a}_{j}"]=m["per_class"][k][b]
    return out

def cols(k):
    return ["accuracy","macro_p","macro_r","macro_f1"]+[f"{x}_{i}" for i in range(k) for x in ("p","r","f1")]

def snapshot(root,prefix,seed,rule,part="test"):
    loc=root/"study"/f"{prefix}_s{seed}"
    h=js(loc/"progress.json")
    ep=h["chosen"][rule]
    f=read(loc/f"ep{ep}_{part}.csv")
    return f,decode(f),ep,h["history"][ep-1]["val"]

def start(root,key):
    t=Path(root)/"tables"
    t.mkdir(exist_ok=True,parents=True)
    return t/key

def save_panel(root,filename,rows,keys,values):
    assert rows
    pd.DataFrame(rows).to_csv(start(root,filename+"_runs.csv"),index=False)
    avg=rows_summary(rows,keys,values)
    avg.to_csv(start(root,filename+".csv"),index=False)
    return avg

def predictions(df,p,labs=CLARITY):
    assert p.shape==(len(df),len(labs))
    return pd.DataFrame({"uid":df.uid,"gold":df.gold,"pred":np.asarray(labs)[p.argmax(1)],
                         **{f"p_{lab}":p[:,j] for j,lab in enumerate(labs)}})

def ensemble(root,choice,meta,phase):
    family=choice["family"]
    mode=choice["winner"]
    k=choice["key"]
    values=[]
    for s in SEEDS:
        f,p,e,_=snapshot(root,mode,s,k,phase)
        assert list(f.uid)==list(meta.uid)
        values.append(p[k])
    prob=np.mean(np.array(values,dtype=float),axis=0)
    d=predictions(meta,prob)
    out=root/"ensembles"
    out.mkdir(exist_ok=True,parents=True)
    d.to_csv(out/f"{family}_{phase}.csv",index=False)
    return prob

def qepanels(root,include_ext=True,include_scale=True,partial=False):
    """Main summaries, identical-checkpoint readouts, ensemble, and prespecified subsets."""
    root=Path(root)
    meta={p:read(root/f"checks/qe_{p}_metadata.csv") for p in ("val","test")}
    y={k:numeric(df.gold,CLARITY) for k,df in meta.items()}
    y9=numeric(meta["test"].fine,EVASION)
    gt=y["test"]
    mt=meta["test"]
    no_tie=mt.fine_votes.ge(2).to_numpy()
    assert no_tie.sum()==275
    ann=np.column_stack([numeric(mt[f"vote{i}"],EVASION) for i in range(1,4)])
    coarse_ann=PARENT[ann]
    names=list(PRIMARY)+[("answer","direct")]
    if include_ext:
        names.extend((f"p{i}_single","direct") for i in range(3))
    if include_scale:
        names.extend((m,"direct") for m in SINGLE_RUNS)
    def exists(m):
        return all((root/f"study/{m}_s{s}/run.json").exists() for s in SINGLE_RUNS.get(m,SEEDS))
    if partial:
        names=[(m,k) for m,k in names if exists(m)]
    choices={}
    for fam,group in [("main",PRIMARY)]:
        if (fam=="main" or include_scale) and all(exists(m) for m,_ in group):
            choices[fam]=write_choice(root,fam)
    rows=[]
    panel={}
    for baseline in ("majority","tfidf_ng11_none","tfidf_ng11_bal","tfidf_ng12_none","tfidf_ng12_bal",
                     "lr_question","lr_answer"):
        def baseline_p(s):
            d=(read(root/"linear"/baseline.replace("lr_","qe_")/f"{s}.csv") if baseline.startswith("lr_")
               else read(root/"qevasion"/baseline/f"predictions_{s}.csv"))
            assert list(d.uid)==list(meta[s].uid)
            return probs(d,CLARITY)
        v=baseline_p("val").argmax(1)
        t=baseline_p("test").argmax(1)
        panel[baseline]=[t]
        rows.append(dict(name=baseline,seed=42,epoch=0,val_f1=score(y["val"],v)["macro_f1"],**score(gt,t)))
    for model,k in names:
        name=f"{model}_{k}"
        panel[name]=[]
        for s in SINGLE_RUNS.get(model,SEEDS):
            df,p,ep,v=snapshot(root,model,s,k)
            assert list(df.uid)==list(mt.uid)
            pred=p[k].argmax(1)
            panel[name].append(pred)
            rows.append(dict(name=name,seed=s,epoch=ep,val_f1=v[k],**score(gt,pred)))
    cm={}
    for fam,c in choices.items():
        val=ensemble(root,c,meta["val"],"val")
        test=ensemble(root,c,mt,"test")
        name=fam+"_ensemble"
        pred=test.argmax(1)
        rows.append(dict(name=name,seed="ensemble",epoch=0,val_f1=score(y["val"],val.argmax(1))["macro_f1"],**score(gt,pred)))
        panel[name]=[pred]
        _,pp,ep,v=snapshot(root,c["winner"],c["representative"],c["key"])
        rep=pp[c["key"]].argmax(1)
        rows.append(dict(name=fam+"_representative",seed=c["representative"],epoch=ep,
                         val_f1=v[c["key"]],**score(gt,rep)))
        panel[fam+"_representative"]=[rep]
        cm[fam]=dict(model=c["winner"],key=c["key"],representative=c["representative"],epoch=ep,
                     representative_metrics=metrics(gt,rep,CLARITY),ensemble_metrics=metrics(gt,pred,CLARITY))
        result=predictions(mt,pp[c["key"]])
        result.to_csv(root/"ensembles"/f"{fam}_representative.csv",index=False)
    save_json(cm,root/"tables/qe_selected.json")
    save_panel(root,"qe_results",rows,["name"],["val_f1",*cols(3)])
    majority="tfidf_ng12_bal"
    compare_pairs=[("weighted_direct","single_direct"),("single_direct",majority),
                   ("lr_answer",majority),("single_direct","answer_direct"),
                   ("dual_direct","single_direct"),("dual_marginal","dual_direct"),
                   ("fine_marginal","single_direct"),("hier_marginal","fine_marginal"),
                   ("first_direct","dual_direct"),("chunk_direct","first_direct"),
                   ("repeat_direct","chunk_direct"),("repeat_direct","first_direct"),
                   ("p1_single_direct","p0_single_direct"),("p2_single_direct","p0_single_direct"),("p2_single_direct","p1_single_direct"),
                   ("p2_single_direct","single_direct"),("main_ensemble","single_direct")]
    if "main" in choices:
        c=choices["main"]
        w=c["winner"]+"_"+c["key"]
        compare_pairs.extend([(w,"single_direct"),(w,"answer_direct"),(w,majority),("main_ensemble",w)])
    # Always available for the fixed ablation plot, even if the validation ranking changes.
    compare_pairs.extend([("first_direct","single_direct"),("first_direct",majority)])
    blocks={"all":np.ones(len(mt),bool),"short":(mt.pair_len<=512).to_numpy(),
            "long":(mt.pair_len>512).to_numpy(),"actual_one":(mt.n_chunks==1).to_numpy(),
            "actual_multi":(mt.n_chunks>1).to_numpy(),"fit_url":mt.fit_interview.to_numpy(),
            "val_url":mt.val_interview.to_numpy(),"unseen_url":(~mt.fit_interview&~mt.val_interview).to_numpy(),
            "no_tie":no_tie,"fine_tie":~no_tie,"unanimous_coarse":mt.coarse_votes.eq(3).to_numpy(),
            "not_unanimous_coarse":mt.coarse_votes.ne(3).to_numpy(),
            "unique_answer":(~mt.answer.duplicated(keep=False)).to_numpy(),
            "shared_answer":mt.answer.duplicated(keep=False).to_numpy()}
    # The released test has no president. Speaker effects use validation and OOF only.
    diffs=[]
    for a,b in dict.fromkeys(compare_pairs):
        if a==b or a not in panel or b not in panel:
            continue
        sub=["all"]
        if "chunk" in a or "repeat" in a:
            sub.extend(["short","long","actual_one","actual_multi"])
        # Report the same paired population for all six size / initialization contrasts.
        if b in ("single_direct","answer_direct") or a.startswith("scale_"):
            sub.append("unseen_url")
        for block in sub:
            ids=blocks[block]
            aa,bb=np.asarray(panel[a])[:,ids],np.asarray(panel[b])[:,ids]
            diffs.append(dict(a=a,b=b,block=block,**compare(gt[ids],aa,bb,mt.interview.to_numpy()[ids],3)))
    pd.DataFrame(diffs).to_csv(start(root,"qe_comparisons.csv"),index=False)
    if all(name+"_direct" in panel for name in SINGLE_RUNS):
        # Both contrasts use the first two entries in SEEDS=(13,42,87).
        # Include the last base result in summaries, never in a matched contrast.
        assert SEEDS[:2]==(13,42)
        paired=[]
        for left,right in [("large","base"),("mnli","large")]:
            a,b=(f"scale_{size}_single_direct" for size in (left,right))
            for block in ("all","unseen_url"):
                ids=blocks[block]
                aa,bb=(np.asarray(panel[m][:2])[:,ids] for m in (a,b))
                result=compare(gt[ids],aa,bb,mt.interview.to_numpy()[ids],3)
                paired.append(dict(a=a,b=b,block=block,seeds="13+42",**result))
        pd.DataFrame(paired).to_csv(start(root,"matched_scale.csv"),index=False)
    groups=[]
    matrices=[]
    for name,preds in panel.items():
        for z,pred in enumerate(preds):
            seed=SEEDS[z] if len(preds) in (2,3) else "fixed"
            cm=metrics(gt,pred,CLARITY)["confusion_matrix"]
            matrices.extend(dict(name=name,seed=seed,gold=CLARITY[i],pred=CLARITY[j],n=cm[i][j])
                            for i in range(3) for j in range(3))
            for block,ids in blocks.items():
                xx=gt[ids]
                groups.append(dict(name=name,seed=seed,block=block,n=int(ids.sum()),
                                   interviews=mt.interview[ids].nunique(),
                                   **{f"support_{i}":int((xx==i).sum()) for i in range(3)},
                                   hit_any=float((coarse_ann[ids]==pred[ids,None]).any(axis=1).mean()),
                                   **score(xx,pred[ids])))
    save_panel(root,"qe_slices",groups,["name","block","n","interviews","support_0","support_1","support_2"],
               ["hit_any",*cols(3)])
    pd.DataFrame(matrices).to_csv(start(root,"confusion.csv"),index=False)
    # Compare the same nine-way probabilities with two decoders, not different epochs.
    out9=[]
    decode_diffs=[]
    moves=[]
    gates=[]
    panel9={}
    for model in dict.fromkeys(m for m,_ in names):
        if not exists(model):
            continue
        prog=js(root/f"study/{model}_s13/progress.json")
        if "fine" not in prog["chosen"]:
            continue
        scores_by={}
        for rule in ("fine","direct","joint","marginal","hard"):
            if rule not in prog["chosen"]: continue
            a,b,aa,bb=[],[],[],[]
            for s in SEEDS:
                frame,pr,ep,v=snapshot(root,model,s,rule)
                pf=pr["fine"].argmax(1)
                hard,margin=pr["hard"].argmax(1),pr["marginal"].argmax(1)
                a.append(margin)
                b.append(hard)
                if rule=="fine":
                    panel9.setdefault(model,[]).append(pf)
                changed=margin!=hard
                assert not ((margin==0)&(hard!=0)).any()
                sc=dict(model=model,seed=s,select=rule,epoch=ep,val_f1=v[rule],
                        f1_9=score(y9,pf,EVASION)["macro_f1"],
                        f1_9_no_tie=score(y9[no_tie],pf[no_tie],EVASION)["macro_f1"],
                        acc9=float(np.mean(pf==y9)),any9=float((ann==pf[:,None]).any(1).mean()),
                        changes=int(changed.sum()),fixed=int((changed&(margin==gt)).sum()),
                        lost=int((changed&(hard==gt)).sum()),neither=int((changed&(margin!=gt)&(hard!=gt)).sum()))
                for j in range(3):
                    yy=np.where(no_tie,y9,ann[:,j])
                    sc[f"tie_annotator_{j+1}"]=score(yy,pf,EVASION)["macro_f1"]
                if "direct" in pr:
                    direct=pr["direct"].argmax(1)
                    aa.append(direct)
                    sc.update(agree_h=float((direct==hard).mean()),agree_m=float((direct==margin).mean()))
                    for typ,pred in (("hard",hard),("marginal",margin)):
                        for agree in (True,False):
                            mask=(direct==pred)==agree
                            gates.append(dict(model=model,seed=s,select=rule,decoder=typ,agree=agree,n=int(mask.sum()),
                                              direct_ok=int((direct[mask]==gt[mask]).sum()),decoded_ok=int((pred[mask]==gt[mask]).sum())))
                for name in ("direct","hard","marginal"):
                    if name in pr:
                        pred=pr[name].argmax(1)
                        info=score(gt,pred)
                        sc[f"{name}_f1"]=info["macro_f1"]
                        for j in range(3):
                            sc[f"{name}_r{j}"]=info[f"r_{j}"]
                for ii in np.flatnonzero(changed):
                    moves.append(dict(model=model,seed=s,select=rule,epoch=ep,uid=mt.uid.iloc[ii],
                                      gold=CLARITY[gt[ii]],hard=CLARITY[hard[ii]],marginal=CLARITY[margin[ii]],
                                      status="fixed" if margin[ii]==gt[ii] else "lost" if hard[ii]==gt[ii] else "neither"))
                out9.append(sc)
            scores_by[rule]=(np.array(a),np.array(b),np.array(aa))
            if rule in ("fine","joint"):
                decode_diffs.append(dict(model=model,select=rule,a="marginal",b="hard",
                                         **compare(gt,a,b,mt.interview,3)))
        if "joint" in scores_by:
            for x,y1 in [("direct","joint"),("direct","fine")]:
                decode_diffs.append(dict(model=model,select="epoch_rule",a=x,b=y1,
                                         **compare(gt,scores_by[x][2],scores_by[y1][2],mt.interview,3)))
    if out9:
        fields=[c for c in pd.DataFrame(out9).columns if c not in ("model","seed","select","epoch")]
        save_panel(root,"hierarchy",out9,["model","select"],fields)
        pd.DataFrame(moves).to_csv(start(root,"changed_predictions.csv"),index=False)
        pd.DataFrame(gates).to_csv(start(root,"head_agreement.csv"),index=False)
        if "dual" in panel9 and "fine" in panel9:
            for x in ["dual","hier"]:
                if x in panel9:
                    for title,mask in [("all",np.ones(len(gt),bool)),("no_tie",no_tie)]:
                        diff=compare(y9[mask],np.asarray(panel9[x])[:,mask],np.asarray(panel9["fine"])[:,mask],
                                     mt.interview.to_numpy()[mask],9)
                        decode_diffs.append(dict(model=x,select="9_"+title,a=x,b="fine",**diff))
        pd.DataFrame(decode_diffs).to_csv(start(root,"hierarchy_comparisons.csv"),index=False)
        fine_rows=[]
        for mod,arr in panel9.items():
            for s,pred in zip(SEEDS,arr):
                fine_rows.append(dict(model=mod,seed=s,**score(y9,pred,EVASION)))
        save_panel(root,"fine_results",fine_rows,["model"],cols(9))
    # The size trials have no follow-up diagnostics. Keep them out of the pair panel.
    return {k:v for k,v in panel.items() if not k.startswith("scale_")},choices

if __name__=="__main__":
    import argparse
    from src.common import RESULTS
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    a=p.parse_args()
    panel,choices=qepanels(a.root,partial=a.partial)
    print(f"{len(panel)} source panels, {len(choices)} validation choices")
