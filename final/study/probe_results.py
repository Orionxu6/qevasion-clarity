"""Paired natural repeats and model-assisted contrasts. Distinguish flipping from paired correctness."""
from pathlib import Path
import pandas as pd
import numpy as np

from src.common import CLARITY
from .audit import read, numeric, probs
from .choice import SEEDS, PRIMARY, SCALE
from .results import save_panel
from .stats import mean_difference

def group_names(choices):
    combos=[("lr_qa","lr_qa"),("lr_answer","lr_answer"),("lr_question","lr_question")]
    for mod,key in [*PRIMARY,("answer","direct"),*((f"p{i}_single","direct") for i in range(3))]:
        name=f"{mod}_{key}"
        combos.append((name,[f"{name}_s{s}" for s in SEEDS]))
    for fam,c in choices.items():
        key=c["winner"]+"_"+c["key"]
        combos.append((fam+"_ensemble",[f"{key}_s{s}" for s in SEEDS]))
        combos.append((fam+"_representative",f"{key}_s{c['representative']}"))
    return combos

def panels(root,which,choices):
    aligned=None
    pp={}
    for name,ids in group_names(choices):
        ps=[]
        for f in (ids if isinstance(ids,list) else [ids]):
            df=read(root/"diagnostics"/which/f"{f}.csv")
            anchor=df[["uid","variant","split","gold","cut","words"]]
            if aligned is None:
                aligned=anchor
                assert not anchor.duplicated(["uid","variant"]).any()
            assert anchor.equals(aligned)
            p=probs(df,CLARITY)
            assert np.array_equal(p.argmax(1),numeric(df.pred,CLARITY))
            ps.append(p)
        if name.endswith("_ensemble"):
            ps=[np.mean(ps,axis=0)]
        pp[name]=np.array(ps).argmax(2)
    return aligned,pp

def natural(root,panel,choices):
    allrows=[]
    differences=[]
    frame,cp=panels(root,"natural",choices)
    for split in ("val","test"):
        mt=read(root/"checks"/f"qe_{split}_metadata.csv")
        prs=read(root/"checks"/f"qe_{split}_pairs.csv")
        pos=dict(zip(mt.uid,range(len(mt))))
        orig_gold=numeric(mt.gold,CLARITY)
        for context in (["equal_prefix","original"] if split=="test" else ["equal_prefix"]):
            if context=="original":
                arrays={("lr_qa" if name=="tfidf_ng12_bal" else name):np.array(values) for name,values in panel.items()}
                order=pos
                y=orig_gold
            else:
                arrays=cp
                order=dict(zip(frame.uid,range(len(frame))))
                y=numeric(frame.gold,CLARITY)
            for same in [True,False]:
                pairs=prs.loc[prs.same==same].copy()
                a=pairs.a.map(order).to_numpy(dtype=int)
                b=pairs.b.map(order).to_numpy(dtype=int)
                assert ((y[a]==y[b])==same).all()
                assert np.array_equal(y[a],orig_gold[pairs.a.map(pos)])
                assert np.array_equal(y[b],orig_gold[pairs.b.map(pos)])
                full={}
                unique=np.unique(np.r_[a,b])
                for name,arr in arrays.items():
                    full[name]=[]
                    for i,x in enumerate(arr):
                        u,v=x[a],x[b]
                        flipped=u!=v
                        both=(u==y[a])&(v==y[b])
                        if context=="equal_prefix" and name in ("answer_direct","lr_answer"):
                            assert not flipped.any()
                        one=(u==y[a])^(v==y[b])
                        if not same:
                            assert not (both&~flipped).any()
                        full[name].append(both)
                        rates=pd.Series(both).groupby(pairs.answer.to_numpy()).mean()
                        allrows.append(dict(split=split,condition=context,name=name,same=same,n=len(a),
                                            answers=pairs.answer.nunique(),interviews=pairs.interview.nunique(),
                                            seed=SEEDS[i] if len(arr)==3 else "fixed",flip=flipped.mean(),
                                            correct_flip=(flipped&both).mean(),both=both.mean(),one=one.mean(),
                                            both_n=both.sum(),flip_n=flipped.sum(),none=(~one&~both).mean(),
                                            row_acc=(x[unique]==y[unique]).mean(),answer_balanced=rates.mean()))
                comparisons=[("p2_single_direct","p0_single_direct"),("p2_single_direct","p1_single_direct"),
                             ("p2_single_direct","single_direct"),("single_direct","answer_direct"),
                             ("dual_direct","single_direct"),("main_ensemble","single_direct"),
                             ("p2_single_direct","lr_question"),("single_direct","lr_question")]
                for fam,c in choices.items():
                    comparisons.append((c["winner"]+"_"+c["key"],"answer_direct"))
                    comparisons.append((c["winner"]+"_"+c["key"],"lr_question"))
                for l,r in dict.fromkeys(comparisons):
                    if l not in full or r not in full:
                        continue
                    d=mean_difference(full[l],full[r],pairs.interview)
                    differences.append(dict(split=split,condition=context,same=same,a=l,b=r,**d))
    pd.DataFrame(differences).to_csv(root/"tables/natural_differences.csv",index=False)
    return save_panel(root,"natural",allrows,["name","split","condition","same","n","answers","interviews"],
                      ["flip","both","one","none","both_n","flip_n","correct_flip","row_acc","answer_balanced"])

def probes(root,choices):
    frame,pp=panels(root,"probe",choices)
    decisions=read(root/"diagnostics/probe_decisions.csv") if (root/"diagnostics/probe_decisions.csv").exists() else read(Path("probes/decisions.csv"))
    info=read(root/"checks/qe_val_metadata.csv")
    decisions=decisions.merge(info[["uid","interview"]],on="uid",validate="one_to_one")
    assert len(decisions)==54 and decisions.interview.nunique()==43
    rid=frame.reset_index().pivot(index="uid",columns="variant",values="index").loc[decisions.uid]
    orig,same,alt=[rid[k].to_numpy() for k in ("original","paraphrase","contrast")]
    assert np.all(frame.cut.values[orig]==frame.cut.values[same]) and np.all(frame.cut.values[orig]==frame.cut.values[alt])
    y=numeric(decisions.gold,CLARITY)
    z=numeric(decisions.expected_clarity,CLARITY)
    g=numeric(frame.gold,CLARITY)
    assert (y!=z).all() and np.array_equal(y,g[orig]) and np.array_equal(y,g[same]) and np.array_equal(z,g[alt])
    cf=frame.cut.to_numpy()[orig]
    masks={"faithful":decisions.keep_same.values,"faithful_uncut":decisions.keep_same.values&~cf,
           "main_alt":decisions.main_alt.values,"main_alt_uncut":decisions.main_alt.values&~cf,
           "incl_medium":decisions.keep_alt.values&(y!=2),"from_nonreply":decisions.keep_alt.values&(y==2),
           "all_high":decisions.alt_high.values,"all_agreed":decisions.keep_alt.values,
           "all_agreed_uncut":decisions.keep_alt.values&~cf}
    records=[]
    for subset,mask in masks.items():
        is_same=subset.startswith("faithful")
        idx=same if is_same else alt
        target=y if is_same else z
        for method,arr in pp.items():
            for i,x in enumerate(arr):
                a=x[orig][mask]
                b=x[idx][mask]
                c=y[mask]
                d=target[mask]
                correct=a==c
                both=correct&(b==d)
                if method in ("answer_direct","lr_answer"):
                    assert np.array_equal(a,b)
                value=dict(subset=subset,kind="same" if is_same else "changed",name=method,n=len(c),
                           n_cut=cf[mask].sum(),interviews=decisions.interview[mask].nunique(),
                           seed=SEEDS[i] if len(arr)==3 else "fixed",acc_orig=correct.mean(),
                           acc_alt=(b==d).mean(),flip=(a!=b).mean(),stay=(a==b).mean(),
                           both=both.mean(),orig_n=correct.sum(),alt_n=(b==d).sum(),both_n=both.sum(),stay_n=(a==b).sum(),
                           conditioned_n=int(correct.sum()),conditional=float(both.sum()/correct.sum()) if correct.any() else np.nan)
                records.append(value)
    # Report the pooled numerator and denominator for conditioning if a seed has no original hits.
    raw=pd.DataFrame(records)
    raw.to_csv(root/"tables/probes_runs.csv",index=False)
    groups=["name","kind","subset","n","n_cut","interviews"]
    out=[]
    for key,f in raw.groupby(groups,sort=False):
        row=dict(zip(groups,key))
        for k in ("acc_orig","acc_alt","flip","stay","both","orig_n","alt_n","both_n","stay_n"):
            row[k]=f[k].mean()
            row[k+"_sd"]=float(f[k].std(ddof=0))
        num=int(f.both_n.sum())
        den=int(f.orig_n.sum())
        row.update(runs=len(f),conditional_num=num,conditional_den=den,conditional_pooled=num/den if den else np.nan)
        out.append(row)
    out=pd.DataFrame(out)
    out.to_csv(root/"tables/probes.csv",index=False)
    return out

def run(root,panel,choices):
    root=Path(root)
    natural(root,panel,choices)
    if (root/"diagnostics/probe").is_dir():
        probes(root,choices)
