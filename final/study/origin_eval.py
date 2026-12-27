"""Evidence for the Thomas 2024 adapted encoder reproduction and truncation intervention."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from src.common import CLARITY,EVASION,RESULTS,save_json,metrics
from .audit import read,js,probs,numeric,matches,assert_close,digest,P2C
from .origin import SIZES,PARTS,MODES
from .choice import SEEDS
from .results import save_panel,score,cols
from .stats import compare
from .ceilings import check as check_limits,run as limits

SIG={"train":"caa75220a936b6f569bb82f34cc6fc8aa2cf0c16ef06892629b099619904a5ba",
     "val":"5c9f498454cbbd7e9bd8742adbdb3a5727c2f8486ba6548a00581ef36cc5801e",
     "test":"ffc7fa64281bb20e178e5faac78813210c7de4d751c24fb0f24a60784d01d83b"}

def sources(root):
    rows=[]
    parts={}
    for name,(n,retained) in SIZES.items():
        x=read(root/f"origin/{name}.csv")
        assert digest(root/f"origin/{name}.csv")==SIG[name]
        m=read(root/f"checks/qe_{name}_metadata.csv")
        assert len(x)==n and sum(~x.cut)==retained
        assert m.uid.equals(x.uid) and m.a_words.equals(x.words)
        assert np.all(x.total==2+x.source+x.body+x.marker+x.target)
        assert np.all(x.cut==(x.total>512)) and np.all(x.absent|x.partial|~x.cut)
        assert np.all(x.kept==np.clip(510-x.source-x.body-x.marker,0,x.target))
        for block,mask in [("all",np.ones(n,bool)),("short",~x.cut),("long",x.cut),("absent",x.absent)]:
            y=numeric(m.gold[mask],CLARITY)
            rows.append(dict(split=name,block=block,n=int(mask.sum()),too_long=int(x.cut[mask].sum()),
                             partial=int(x.partial[mask].sum()),hidden=int(x.absent[mask].sum()),
                             already_in_full=int(x.substring[mask].sum()),
                             **{f"n_{k}":int((y==k).sum()) for k in range(3)}))
        parts[name]=m if name=="test" else m[~x.cut].reset_index(drop=True)
    pd.DataFrame(rows).to_csv(root/"tables/origin_inputs.csv",index=False)
    check_limits()
    limits(root)
    return parts

def check_output(path,meta,labs,entry):
    tab=read(path)
    y=meta.gold if labs==CLARITY else meta.fine
    assert tab.id.equals(meta.uid) and tab.gold.equals(y)
    p=probs(tab,labs)
    v=p.argmax(1)
    assert np.array_equal(numeric(tab.prediction,labs),v)
    assert_close(np.asarray(tab.probability.map(json.loads).tolist()),p)
    matches(metrics(numeric(y,labs),v,labs),entry)
    return p

def suite(root,meta,prefix):
    accum=prefix=="accum"
    assert prefix in ("origin","accum")
    table=root/"tables"
    info=read(root/"origin/test.csv")
    sig=js(root/"origin/fingerprints.json")
    assert digest(root/"origin/fingerprints.json")=="e5ee87787898bbf083480a1a3904d41ae29a732e410578294b146a21171af90f"
    gathered={}
    schedules=[]
    rows=[]
    tests=[]
    test=meta["test"]
    train=meta["train"]
    y=numeric(test.gold,CLARITY)
    y9=numeric(test.fine,EVASION)
    g=test.interview.values
    blocks={"all":np.ones(len(test),bool),"short":~info.cut.values,"long":info.cut.values,
            "absent":info.absent.values}
    histories={}
    trace=[]
    for mode in MODES:
        for seed in SEEDS:
            dest=root/prefix/f"{mode}_s{seed}"
            rec=js(dest/"run.json")
            step=js(dest/"progress.json")
            for key in ("seed","mode","initial_head","history","signatures"):
                assert rec[key]==step[key]
            assert rec["seed"]==seed and rec["mode"]==mode and rec["signatures"]==sig
            assert rec["precision"]=="fp32" and rec["train_batch"]==1 and rec["eps" if "eps" in rec else "epsilon"]==1e-6
            assert rec["weight_decay"]==0 and rec["lr"]==1e-5
            assert rec["revision"]=="e2da8e2f811d1448a5b465c236feacd80ffbac7b"
            assert rec["sizes"]=={"train":1843,"val":345,"test":308}
            labels=CLARITY if mode=="clarity" else EVASION
            assert rec["labels"]==labels
            assert rec["epochs"]==len(rec["history"])==5
            if accum:
                base=js(root/f"origin/{mode}_s{seed}/run.json")
                for key in ("mode","seed","initial_head","signatures","lr","epsilon","precision","device",
                            "torch_version","revision","labels","n_params","weight_decay","sizes"):
                    assert rec[key]==base[key],key
                assert rec["effective_batch"]==rec["accumulation"]==16
                assert rec["optimizer_rng_checked"]
                prev=rec["rng_cuda_initial"]
                cpu=rec["rng_cpu_initial"]
            for ep,item in enumerate(rec["history"],1):
                assert item["epoch"]==ep and item["steps"]==(116 if accum else len(train))
                if accum:
                    assert item["examples"]==len(train) and item["sizes"]==[16]*115+[3]
                    assert len(item["sizes"])==item["steps"] and sum(item["sizes"])==len(train)
                    order=np.random.default_rng([seed,ep]).permutation(len(train))
                    assert item["order"]==base["history"][ep-1]["order"]==hashlib.sha256(order.tobytes()).hexdigest()
                    assert item["rng_before"]==prev and item["cpu_before"]==cpu
                    prev,cpu=item["rng_after"],item["cpu_after"]
                    assert prev!=item["rng_before"] and len(prev)==len(cpu)==64
                assert 0<item["train_loss"]<1e3
                histories.setdefault((seed,ep),set()).add(item["order"])
                out=check_output(dest/f"val_{ep}.csv",meta["val"],labels,item["validation"])
                # Document concentration at all five epochs, without selecting a different model.
                matrix=np.asarray(item["validation"]["confusion_matrix"])
                calls=matrix.sum(axis=0)
                assert matrix.shape==(len(labels),len(labels)) and calls.sum()==345
                assert np.array_equal(calls,np.bincount(out.argmax(1),minlength=len(labels)))
                trace.append(dict(mode=mode,seed=seed,epoch=ep,n=345,classes=len(labels),
                                  predicted_classes=int((calls>0).sum()),max_count=int(calls.max()),
                                  macro_f1=item["validation"]["macro_f1"],train_loss=item["train_loss"],
                                  confusion=" ".join(map(str,matrix.ravel()))))
            checks={}
            nconflicts=0
            for view in PARTS:
                p=check_output(dest/f"test_{view}.csv",test,labels,rec["test"][view])
                if view!="right":assert_close(p[blocks["short"]],checks["right"][blocks["short"]])
                checks[view]=p
                groups=pd.Series(p.argmax(1)).groupby(info[view+"_input"])
                nconflicts+=int(groups.nunique().gt(1).sum())
                variants={"direct":p} if mode=="clarity" else {
                    "fine":p,"hard":P2C[p.argmax(1)],"sum":p@P2C}
                for key,values in variants.items():
                    gathered.setdefault((view,key),[]).append(values.argmax(1))
            assert nconflicts==0
            schedules.append(dict(seed=seed,mode=mode,epochs=len(rec["history"]),seconds=rec["wall_sec"],
                                  peak_mib=rec["peak_mib"],params=rec["n_params"],updates=sum(t["steps"] for t in rec["history"]),
                                  input_conflicts=nconflicts,final_val=rec["history"][-1]["validation"]["macro_f1"]))
    assert len(histories)==15 and all(len(z)==1 for z in histories.values())
    for (view,key),pred in gathered.items():
        labels=EVASION if key=="fine" else CLARITY
        actual=y9 if key=="fine" else y
        for block,mask in blocks.items():
            for seed,v in zip(SEEDS,pred):
                hit=score(actual[mask],v[mask],labels)
                matrix=np.bincount(len(labels)*actual[mask]+v[mask],minlength=len(labels)**2)
                row=dict(rule=key,view=view,block=block,seed=seed,n=int(mask.sum()),groups=len(set(g[mask])),
                         classes=len(labels),confusion=" ".join(map(str,matrix)),**hit)
                rows.append(row)
            targets=[]
            if view=="keep":targets.extend([("mask",key),("right",key)])
            if key=="direct" and view=="right":targets.append((view,"hard"))
            if key=="sum":targets.append((view,"hard"))
            for baseline,rule in targets:
                a=np.stack(pred)[:,mask]
                b=np.stack(gathered[baseline,rule])[:,mask]
                t=actual[mask]
                u=(a==t)
                w=(b==t)
                tests.append(dict(block=block,a=view+"_"+key,b=baseline+"_"+rule,
                          gain=float((u&~w).sum(1).mean()),loss=float((w&~u).sum(1).mean()),
                          changed=float((a!=b).sum(1).mean()),**compare(t,a,b,g[mask],len(labels))))
    save_panel(root,prefix+"_overall",rows,["view","rule","block","n","groups","classes"],cols(9))
    pd.DataFrame(tests).to_csv(table/f"{prefix}_comparisons.csv",index=False)
    pd.DataFrame(schedules).to_csv(table/f"{prefix}_schedule.csv",index=False)
    assert len(trace)==30
    pd.DataFrame(trace).to_csv(table/f"{prefix}_validation.csv",index=False)
    save_json({"training_runs":len(schedules),"snapshots":len(schedules)*8,"input_files":SIG,
               "summary_panels":len(rows)//3,"paired_intervals":len(tests),"fixed_epoch":5},
              root/f"checks/{prefix}.json")
    print(f"Verified {len(schedules)} {prefix} runs, {len(rows)//3} summary panels, {len(tests)} contrasts")
    return gathered

def run(root):
    root=Path(root)
    meta=sources(root)
    single=suite(root,meta,"origin")
    if not (root/"accum").is_dir():return
    accumulated=suite(root,meta,"accum")
    assert single.keys()==accumulated.keys() and len(single)==12
    t=meta["test"]
    groups=t.interview.values
    info=read(root/"origin/test.csv")
    rows=[]
    for view,key in single:
        labels=EVASION if key=="fine" else CLARITY
        ref=numeric(t.fine if key=="fine" else t.gold,labels)
        for block,m in (("all",np.ones(len(t),bool)),("long",info.cut.values),("absent",info.absent.values)):
            a=np.stack(accumulated[view,key])[:,m]
            b=np.stack(single[view,key])[:,m]
            rows.append(dict(view=view,rule=key,block=block,
                     **compare(ref[m],a,b,groups[m],len(labels))))
    assert len(rows)==36
    pd.DataFrame(rows).to_csv(root/"tables/accum_between.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--design-only",action="store_true")
    a=p.parse_args()
    if a.design_only:sources(a.root)
    else:run(a.root)
