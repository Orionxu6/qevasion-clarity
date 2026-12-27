"""Per-fit wall time and peak CUDA allocations. Excludes preprocessing and separate inference jobs."""
from pathlib import Path
import argparse
from collections import Counter
import pandas as pd
from .audit import js
from src.common import RESULTS

def group(family,tag):
    if family!="study":return family
    for key,prefix in [
         ("window_folds",tuple(f"fold{i}_{mode}_" for i in range(5) for mode in ("first","chunk","repeat"))),
         ("standard_folds",("fold",)),("pair_folds",("p0_fold","p1_fold","p2_fold")),
         ("paired",("p0_","p1_","p2_")),("source",("clean_","matched_")),
         ("scale",("scale_",)),("transfer",("w100_","w10_","w30_","old9k_"))]:
        if tag.startswith(prefix):return key
    return "core"

EXPECTED={"core":27,"paired":9,"standard_folds":15,"pair_folds":15,"window_folds":15,
          "source":18,"scale":7,"transfer":19,"origin":6,"seven":6}

def run(root,partial=False):
    rows=[]
    for folder in ("study","origin","seven"):
        for f in sorted((root/folder).rglob("run.json")):
            tag=f.parent.relative_to(root/folder).as_posix().replace("/","_")
            if folder=="seven" and not tag.startswith(("row_fold","group_fold")):continue
            rec=js(f)
            category=group(folder,tag)
            if folder=="study":
                secs=rec["wall_sec"]
                device=rec["gpu"]
                peak=rec["peak_allocated_MiB"]
                kind="fp16" if rec["settings"]["fp16"] else "fp32"
                planned=rec["planned_steps"]
                skips=sum(r["skipped_amp_steps"] for r in rec["history"])
                batch=rec["effective_batch"]
            elif folder=="origin":
                device=rec["device"]
                secs=rec["wall_sec"]
                kind,peak=rec["precision"],rec["peak_mib"]
                batch=rec.get("effective_batch",rec["train_batch"])
                planned,skips=None,None
            else:
                device=rec["gpu"]
                secs=rec["seconds"]
                kind,peak=rec["precision"],rec["peak_mib"]
                batch=rec["batch"]
                planned,skips=None,None
            assert peak>0 and secs>0 and device and len(rec["history"])>0
            rows.append(dict(family=category,tag=tag,seed=rec["seed"],device=device,precision=kind,
                       effective_batch=batch,wall_sec=secs,peak_allocated_MiB=peak,epochs=len(rec["history"]),
                       planned_amp_updates=planned,skipped_amp_updates=skips))
    records=pd.DataFrame(rows)
    assert not records.duplicated(["family","tag"]).any()
    counts=Counter(records.family)
    expected=dict(EXPECTED)
    if (root/"tables/choice_main.json").exists():
        winner=js(root/"tables/choice_main.json")["winner"]
        expected["source"]=6*len({"single","dual",winner})
    if not partial:assert counts==expected,(counts,expected)
    else:assert all(n<=expected[key] for key,n in counts.items())
    pooled=[]
    for (cat,device),p in records.groupby(["family","device"],sort=True):
        pooled.append(dict(family=cat,device=device,runs=len(p),epochs=int(p.epochs.sum()),
                       hours=p.wall_sec.sum()/3600,median_minutes=p.wall_sec.median()/60,
                       max_peak_GiB=p.peak_allocated_MiB.max()/1024))
    table=pd.DataFrame(pooled)
    assert table.runs.sum()==len(records)
    records.to_csv(root/"tables/compute_runs.csv",index=False)
    table.to_csv(root/"tables/compute_groups.csv",index=False)
    print("Training timers",len(records),"runs",table.epochs.sum(),"epochs",round(table.hours.sum(),4),"summed hours")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    run(Path(RESULTS),p.parse_args().partial)
