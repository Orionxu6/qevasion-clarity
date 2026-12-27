"""Independent integrity checks for disjoint splits, pooled predictions and diagnostic derivatives."""
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.common import CLARITY, EVASION, WGM_LABELS, RESULTS, save_json, metrics
from .audit import (read,js,numeric,probs,matches,assert_close,check_csv,
                    get_meta,PARENT, digest)
from .choice import SEEDS,select
from .results import snapshot,score,cols
from .probe_results import group_names

def baseline_files(root,partial=False):
    models=["qe_question","qe_answer","qe_qa","w100_question_s42"]
    models.extend(f"w{b}_{v}_s{s}" for b in (10,30,100) for v in ("majority","qa","answer") for s in SEEDS)
    models.extend(f"{group}_{v}_s{s}" for group in ("matched","clean") for v in ("majority","lr") for s in SEEDS)
    models.extend(f"fold{f}_lr_{v}" for f in range(5) for v in ("answer","question","qa"))
    assert {f.parent.name for f in (root/"linear").glob("*/run.json")}==set(models)
    paths=set()
    for tag in models:
        splits=["test"] if "majority" in tag else ["val","test"]
        cfg=js(root/"linear"/tag/"run.json")
        if "val_grid" in cfg:
            best=max(cfg["val_grid"],key=lambda x:x["val"])
            assert best["C"]==cfg["C"]
            assert_close(best["val"],cfg["val"]["macro_f1"])
        paths.update(root/f"linear/{tag}/{s}.csv" for s in splits)
    assert set((root/"linear").glob("*/*.csv"))==paths and len(paths)==101
    paths={root/f"qevasion/{method}/predictions_{s}.csv" for method in
           ("majority","tfidf_ng11_bal","tfidf_ng11_none","tfidf_ng12_bal","tfidf_ng12_none") for s in ("val","test")}
    assert set((root/"qevasion").glob("*/predictions*.csv"))==paths
    expected={f"{k}_predictions_test.csv" for k in ("direct_tfidf","majority","retrain_tfidf")}
    expected.add("retrain_tfidf_predictions_val.csv")
    assert {p.name for p in (root/"transfer").glob("*predictions*.csv")}==expected
    if not partial:
        assert {p.stem for p in (root/"diagnostics").glob("w_direct_s*.csv")}=={f"w_direct_s{s}" for s in SEEDS}

def check_splits(root):
    m={}
    out={}
    for task,n in (("qe_train",2926),("qe_val",522),("qe_test",308),("qe_pool",3448),
                   ("wgm_pool",37934),("wgm_test",1720)):
        x=read(root/f"checks/{task}_metadata.csv")
        m[task]=x
        assert len(x)==n and x.uid.is_unique and not x.gold.isna().any()
        assert np.all(x.pair_len==x.q_tokens+x.a_tokens+4)
        assert np.all(x.truncated==(x.pair_len>512))
        assert (x.a_words>0).all() and (x.q_words>0).all()
        if not task.startswith("qe_"):continue
        pairs=read(root/f"checks/{task}_pairs.csv")
        allowed={(x.at[i,"uid"],x.at[j,"uid"],k[0],k[1],x.at[i,"gold"]==x.at[j,"gold"])
                 for k,g in x.groupby(["interview","answer"]) for i,j in combinations(g.index,2)
                 if x.at[i,"question"]!=x.at[j,"question"]}
        assert len(pairs)==len(allowed) and allowed==set(pairs.itertuples(index=False,name=None))
        out[task+"_pairs"]=len(allowed)
    for task in ("qe_train","qe_val","qe_pool"):
        items=m[task]
        assert (items.fit_interview ^ items.val_interview).all()
        assert items.fit_interview.sum()==(0 if task=="qe_val" else 2926)
        assert items.val_interview.sum()==(0 if task=="qe_train" else 522)
    assert set(m["qe_train"].uid).isdisjoint(m["qe_val"].uid)
    # Pool rows use raw-* IDs. Train/val use independently numbered local IDs.
    for key,flag in (("qe_train","fit_interview"),("qe_val","val_interview")):
        seg=m["qe_pool"].loc[m["qe_pool"][flag]].reset_index(drop=True)
        for col in ("question","answer","interview","pair","speaker"):
            assert np.array_equal(pd.factorize(seg[col],sort=False)[0],m[key][col])
        fields=["gold","fine","q_words","a_words","q_tokens","a_tokens","template_len"]
        assert seg[fields].equals(m[key][fields])
    q=m["qe_test"]
    a=np.stack([numeric(q["vote"+str(i)],EVASION) for i in range(1,4)],axis=1)
    g=numeric(q.gold,CLARITY)
    f=numeric(q.fine,EVASION)
    ct=(a[:,:,None]==np.arange(9)).sum(axis=1)
    tie=ct.max(1)==1
    assert np.all(np.where(tie,a[:,0],ct.argmax(1))==f)
    assert np.all(ct.max(1)==q.fine_votes)
    coarse=(PARENT[a][:,:,None]==np.arange(3)).sum(axis=1)
    assert np.all(coarse.max(1)==q.coarse_votes)
    assert np.all((PARENT[a]==g[:,None]).sum(axis=1)==q.coarse_votes)
    assert tie.sum()==33 and int((g!=PARENT[f]).sum())==13
    assert not np.any((g!=PARENT[f])&~tie)
    assert q.speaker.nunique()==1 and q.interview.nunique()==56
    assert not (q.fit_interview&q.val_interview).any()
    assert int((~(q.fit_interview|q.val_interview)).sum())==190
    out.update(fine_ties=int(tie.sum()),coarse_no_majority=int(q.coarse_votes.eq(1).sum()),
               coarse_fine_disagreement=int((g!=PARENT[f]).sum()),test_groups=int(q.interview.nunique()))
    votes=q.assign(mapped=np.array(CLARITY)[PARENT[f]],mismatch=g!=PARENT[f])
    votes.groupby(["fine_votes","coarse_votes","gold","mapped","mismatch"]).size().reset_index(
        name="n").to_csv(root/"tables/annotation_votes.csv",index=False)
    mat=read(root/"checks/fold_membership.csv")
    assert mat.uid.equals(m["qe_pool"].uid) and (mat.drop(columns="uid").eq("out").sum(axis=1)==1).all()
    for i in range(5):
        roles=mat[f"fold{i}"]
        assert set(roles)=={"fit","val","out"}
        assert roles.groupby(m["qe_pool"].interview).nunique().max()==1
        assert np.all((roles=="out")==m["qe_pool"].fold.eq(i))
    w=m["wgm_pool"]
    t=m["wgm_test"]
    mat=read(root/"checks/wgm_membership.csv")
    assert mat.uid.equals(w.uid)
    assert t.prompt.nunique()==1720 and (t.q_seen|t.a_seen).sum()==10
    ref=mat.s42_p100
    assert ref.eq("val").sum()==3787 and ref.eq("fit").sum()==34147
    for s in SEEDS:
        prior=set()
        for b in (10,30,100):
            roles=mat[f"s{s}_p{b}"]
            assert (roles.eq("val")==ref.eq("val")).all()
            assert roles.groupby(w.prompt).nunique().max()==1
            ids=set(w.uid[roles.eq("fit")])
            assert prior<ids
            prior=ids
        assert roles.equals(ref)
    blocked=js(root/"checks/source_splits.json")
    members=js(root/"checks/source_rows.json")
    for s in SEEDS:
        def frame(arm):
            name=f"{arm}_s{s}"
            k=blocked[name]
            assert k["fit"]==2315 and k["val"]==488 and k["answer_seen"]==0
            if arm=="clean": assert k["same_test_source"]==0
            d=m["qe_train"].set_index("uid").loc[members[name]]
            assert d.index.is_unique and len(d)==2315
            b=pd.cut(d.a_words,[-1,100,250,500,np.inf],labels=False)
            return d.groupby(["fine",b]).size().sort_index()
        assert frame("matched").equals(frame("clean"))
    out.update(grouped_outer_folds=5,prompt_budgets=9,matched_source_splits=3)
    return out

def length_files(root):
    summary=read(root/"tables/length_only.csv")
    count=0
    for task,model,labs in [("qe","single_s42",CLARITY),("wgm","w100_base_s42",WGM_LABELS)]:
        for v in ("a","qa"):
            line=summary[(summary.task==task)&(summary.view==v)].iloc[0]
            for s in ("val","test"):
                p=root/f"diagnostics/length_only/{task}_{v}_{s}.csv"
                meta=get_meta(root,model,s)
                d=read(p)
                obs=check_csv(p,meta,labs)
                assert_close(obs["macro_f1"],line["val_f1" if s=="val" else "macro_f1"])
                if s=="test":
                    sc=score(numeric(meta.gold,labs),numeric(d.pred,labs),labs)
                    assert_close([sc[x] for x in cols(len(labs))],[line[x] for x in cols(len(labs))])
                if v=="a":
                    assert d.groupby(meta.a_words).pred.nunique().max()==1
                count+=1
    assert len(list((root/"diagnostics/length_only").glob("*.csv")))==count==8
    w=read(root/"tables/length_weights.csv")
    mt=read(root/"checks/wgm_test_metadata.csv")
    assert w.uid.equals(mt.uid) and w.a_words.equals(mt.a_words)
    table=pd.crosstab(w.a_words,mt.gold,values=w.weight,aggfunc="sum").fillna(0)
    assert_close(table.iloc[:,0],table.iloc[:,1])
    assert (w.weight>0).sum()==682 and np.isclose(w.weight.sum(),444)
    return count

def ensembles(root):
    rows=0
    for family in ("main",):
        c=select(root,family)
        assert c==js(root/f"tables/choice_{family}.json")
        for split in ("test","val"):
            phase=read(root/f"checks/qe_{split}_metadata.csv")
            table=read(root/f"ensembles/{family}_{split}.csv")
            assert table.uid.equals(phase.uid) and table.gold.equals(phase.gold)
            ps=[snapshot(root,c["winner"],s,c["key"],split)[1][c["key"]] for s in SEEDS]
            p=np.mean(ps,axis=0)
            assert_close(p,probs(table,CLARITY))
            assert np.array_equal(p.argmax(1),numeric(table.pred,CLARITY))
            rows+=1
            if split=="test":
                single=read(root/f"ensembles/{family}_representative.csv")
                assert single.uid.equals(phase.uid) and single.gold.equals(phase.gold)
                assert_close(ps[SEEDS.index(c["representative"])],probs(single,CLARITY))
                assert np.array_equal(probs(single,CLARITY).argmax(1),numeric(single.pred,CLARITY))
                rows+=1
    meta=read(root/"checks/wgm_test_metadata.csv")
    for mode in ("base","warm"):
        x=read(root/f"ensembles/w100_{mode}_test.csv")
        assert x.uid.equals(meta.uid) and x.gold.equals(meta.gold)
        pp=np.stack([snapshot(root,"w100_"+mode,s,"target")[1]["target"] for s in SEEDS])
        assert_close(pp.mean(0),probs(x,WGM_LABELS))
        assert np.array_equal(pp.mean(0).argmax(1),numeric(x.pred,WGM_LABELS))
        rows+=1
    assert len(list((root/"ensembles").glob("*.csv")))==rows==5
    return rows

def oof_files(root):
    meta=read(root/"checks/qe_pool_metadata.csv")
    pool=read(root/"tables/oof_pooled.csv")
    expected=set(pool.name)
    files={p.stem:p for p in (root/"ensembles/oof").glob("*.csv")}
    assert expected==set(files) and len(files)==19
    for name,f in files.items():
        x=read(f)
        fine=name in ("dual_fine","hier_fine")
        labels=EVASION if fine else CLARITY
        assert x.uid.equals(meta.uid) and x.fold.equals(meta.fold)
        assert x.gold.equals(meta.fine if fine else meta.gold)
        y=numeric(x.gold,labels)
        pred=numeric(x.pred,labels)
        if not name.endswith("_hard"):
            assert np.array_equal(probs(x,labels).argmax(1),pred)
        for block,mask in [("all",np.ones(len(x),bool)),("no_fit_answer",~meta.answer_seen_in_fold.values)]:
            row=pool[(pool.name==name)&(pool.block==block)].iloc[0]
            assert row.n==sum(mask)
            f1=f1_score(y[mask],pred[mask],average="macro",labels=range(len(labels)),zero_division=0)
            assert_close(f1,row.macro_f1)
    return len(files)

def diagnostic_files(root):
    paths=root/"diagnostics"
    ids=set()
    for _,names in group_names({}):
        ids.update([names] if isinstance(names,str) else names)
    out={}
    for name in ("natural","probe"):
        if name=="probe" and not (paths/name).exists():continue
        assert {f.stem for f in (paths/name).glob("*.csv")}==ids
        for i,key in enumerate(sorted(ids)):
            x=read(paths/name/(key+".csv"))
            assert x.words.gt(0).all() and not x.duplicated(["uid","variant"]).any()
            frame=x[["uid","split","variant","cut","gold","words"]]
            if i==0:
                prior=frame
                if name=="natural":
                    assert set(frame.variant)=={"natural"}
                    for s in ("val","test"):
                        pr=read(root/f"checks/qe_{s}_pairs.csv")
                        m=read(root/f"checks/qe_{s}_metadata.csv").set_index("uid")
                        seg=frame[frame.split==s].set_index("uid")
                        assert set(seg.index)==set(pr.a)|set(pr.b)
                        assert seg.gold.equals(m.loc[seg.index,"gold"])
                        assert seg.words.le(m.loc[seg.index,"a_words"]).all()
                else:
                    v=read(paths/"probe_decisions.csv")
                    assert frame.uid.nunique()==len(v)==54 and len(frame)==162
                    assert set(frame.variant)=={"original","contrast","paraphrase"} and set(frame.uid)==set(v.uid)
                    assert v.keep_same.sum()==53 and v.main_alt.sum()==37
                    assert frame.groupby("uid").words.nunique().max()==1
                    assert frame.groupby("uid").cut.nunique().max()==1
            else:
                assert prior.equals(frame)
            assert np.array_equal(probs(x,CLARITY).argmax(1),numeric(x.pred,CLARITY))
        out[name+"_files"]=len(ids)
        out[name+"_rows_per_file"]=len(prior)
    return out

def readout_files(root,partial=False):
    rows=read(root/"tables/readouts_runs.csv")
    n=0
    for (setting,seed),g in rows.groupby(["setting","seed"]):
        pool="pool" if setting.startswith("fold") else "test"
        m=read(root/f"checks/qe_{pool}_metadata.csv")
        p=read(root/f"diagnostics/readouts/{setting}_s{seed}.csv")
        assert p.uid.equals(m.uid) and p.gold.equals(m.gold)
        assert g.decoder.nunique()==len(g)
        for row in g.itertuples():
            z=p[[f"normalized_score_{row.decoder}_{k}" for k in range(3)]].values
            assert_close(z.sum(1),np.ones(len(z)))
            assert np.isfinite(z).all() and z.min()>=0 and z.max()<=1+1e-12
            assert np.array_equal(z.argmax(1),numeric(p["choice_"+row.decoder],CLARITY))
            f1=f1_score(numeric(p.gold,CLARITY),z.argmax(1),average="macro",labels=[0,1,2],zero_division=0)
            assert_close(f1,row.macro_f1)
        n+=1
    if not partial:
        assert n==len(list((root/"diagnostics/readouts").glob("*.csv")))==17
    return n

def selected(root):
    out={}
    for task,labs in (("qe",CLARITY),("wgm",WGM_LABELS)):
        m=read(root/f"checks/{task}_test_metadata.csv")
        d=read(root/f"selected/{task}/predictions.csv")
        entries=js(root/f"selected/{task}/metrics.json")
        checked=0
        for (model,seed),x in d.groupby(["model","seed"]):
            assert x.uid.tolist()==m.uid.tolist() and x.gold.tolist()==m.gold.tolist()
            pred=numeric(x.prediction,labs)
            p=probs(x,labs)
            assert x.id.equals(x.uid)
            assert_close(np.stack(x.probability.map(json.loads)),p)
            if model.startswith("direct"):
                prior=probs(x,CLARITY,"source_p_")
                assert_close(prior[:,2],p[:,1])
                assert np.all((prior.argmax(1)==2).astype(int)==pred)
            else: assert np.all(p.argmax(1)==pred)
            matches(metrics(numeric(x.gold,labs),pred,labs),entries[model][str(seed)])
            if model in ("main_representative","main_ensemble","scale_representative","scale_ensemble",
                         "w100_base_ensemble","w100_warm_ensemble","tfidf_ng12_bal","majority"):
                local=root/f"selected/{task}/{model}"
                one=read(local/"predictions.csv")
                assert list(one)[:4]==["id","gold","prediction","probability"]
                assert one.id.tolist()==x.uid.tolist() and one.gold.tolist()==x.gold.tolist()
                assert one.prediction.tolist()==x.prediction.tolist()
                assert_close(np.stack(one.probability.map(json.loads)),p)
                assert_close(probs(one,labs),p)
                matches(metrics(numeric(one.gold,labs),pred,labs),js(local/"metrics.json"))
            checked+=1
        assert checked==sum(len(t) for t in entries.values())
        out[task+"_records"]=len(d)
        out[task+"_runs"]=checked
    return out

def run(root,partial=False):
    root=Path(root)
    read.cache_clear()
    js.cache_clear()
    baseline_files(root,partial)
    report=dict(checked_splits=check_splits(root),length_files=length_files(root),
                readout_files=readout_files(root,partial),**selected(root))
    if not partial:
        report.update(ensemble_files=ensembles(root),oof_files=oof_files(root),**diagnostic_files(root))
    save_json(report,root/"checks/derived.json")
    print("Derivative checks passed:",{k:v for k,v in report.items() if k!="checked_splits"})
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    run(a.root,a.partial)
