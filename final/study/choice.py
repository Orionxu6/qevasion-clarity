"""Freeze configurations from validation histories alone. No test csv or test metric is read."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from src.common import RESULTS, save_json, log

SEEDS=(13,42,87)
PRIMARY=(
    ("single","direct"),
    ("weighted","direct"),
    ("dual","direct"),
    ("dual","marginal"),
    ("fine","marginal"),
    ("hier","marginal"),
    ("first","direct"),
    ("chunk","direct"),
    ("repeat","direct"),
)
SCALE=tuple((f"scale_{size}_{mode}","direct") for size in ("base","large") for mode in ("single","first","chunk"))
# Completed fits only. There is no selection among these single-head records.
SINGLE_RUNS={"scale_base_single":SEEDS, "scale_large_single":(13,42), "scale_mnli_single":(13,42)}
def select(root,family="main"):
    if family != "main":
        raise ValueError("No selection for the incomplete size comparison")
    root=Path(root)
    opts={"main":PRIMARY,"scale":SCALE}[family]
    table=[]
    for prefix,k in opts:
        rows=[]
        for s in SEEDS:
            tag=f"{prefix}_s{s}"
            path=root/"study"/tag/"progress.json"
            x=json.loads(path.read_bytes())
            assert [v["epoch"] for v in x["history"]]==[1,2,3,4,5]
            best=max(x["history"],key=lambda v:v["val"][k])
            assert best["epoch"]==x["chosen"][k]
            rows.append(dict(tag=tag,seed=s,epoch=best["epoch"],f1=best["val"][k],
                             history_hash=hashlib.sha256(path.read_bytes()).hexdigest()))
        v=[r["f1"] for r in rows]
        table.append(dict(mode=prefix,key=k,val_mean=float(np.mean(v)),val_sd=float(np.std(v)),runs=rows))
    winning=max(table,key=lambda r:r["val_mean"])
    representative=max(winning["runs"],key=lambda v:v["f1"])
    return dict(family=family,rule="mean of the three best validation macro-F1; earlier index wins ties",
                winner=winning["mode"],key=winning["key"],val_mean=winning["val_mean"],
                val_sd=winning["val_sd"],representative=representative["seed"],candidates=table)

def write_choice(root,family):
    root=Path(root)
    c=select(root,family)
    rows=[dict(family=family,mode=r["mode"],readout=r["key"],val_mean=r["val_mean"],val_sd=r["val_sd"],
               **{f"val_{q['seed']}":q["f1"] for q in r["runs"]},
               **{f"ep_{q['seed']}":q["epoch"] for q in r["runs"]}) for r in c["candidates"]]
    (root/"tables").mkdir(exist_ok=True,parents=True)
    save_json(c,root/"tables"/f"choice_{family}.json")
    pd.DataFrame(rows).to_csv(root/"tables"/f"validation_{family}.csv",index=False)
    log(f"{family} -> {c['winner']} {c['key']}, validation {c['val_mean']:.5f} +/- {c['val_sd']:.5f}, representative {c['representative']}")
    return c
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=("main",))
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    args=p.parse_args()
    write_choice(args.root,args.family)
