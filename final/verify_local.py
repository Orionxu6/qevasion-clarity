"""Independent check of labeled local deliverables after training.

Usage: python3 verify_local.py [results]
Python >=3.11. No third-party packages, training data, weights or network.
The public report contains de-identified aggregate evidence; use verify_report.py there.
"""
import argparse
import collections
import csv
import json
import math
import statistics
from pathlib import Path
from verify_report import check,eq,readj,readcsv,recalc,distribution,extra_checks,lexical,resource_use
Q=["Clear Reply","Ambivalent","Clear Non-Reply"]
W=["compliance","refusal"]

def check_row(r,labs,run):
    if "uid" in r:check(r["id"]==r["uid"],run)
    p,idx=distribution(r,labs)
    raw=json.loads(r["probability"])
    check(len(raw)==len(labs),run)
    for a,b in zip(raw,p): eq(a,b,"probability vector differs from named columns",atol=1e-13)
    if run[0] in ("direct_single","direct_lr"):
        check(labs==W,"source label mapping on wrong task")
        orig,o=distribution(r,Q,"source_p_")
        eq(p[1],orig[2],"refusal mass")
        eq(p[0],orig[0]+orig[1],"compliance mass",atol=1e-7)
        idx=int(o==2)
    check(labs[idx]==r["prediction"] and r["gold"] in labs,run)
    return (r["id"],r["gold"],r["prediction"],r["probability"])

def evaluate(root,task,n):
    folder=root/"selected"/task
    stats=readj(folder/"metrics.json")
    table="qe_results" if task=="qe" else "wgm"
    summaries=[r for r in readcsv(root/"tables"/(table+".csv")) if r.get("block","all")=="all"]
    tab={r["name"]:r for r in summaries}
    check(len(tab)==len(summaries),"duplicate summary row")
    split=[r for r in readcsv(root/"tables"/(table+"_runs.csv")) if r.get("block","all")=="all"]
    parts={(r["name"],r["seed"]):r for r in split}
    check(set(stats)==set(tab) and len(parts)==len(split),task+" model names")
    prefix,labs,counts=("test-",Q,[79,206,23]) if task=="qe" else ("wgm-test-",W,[1157,563])
    expected={prefix+str(j) for j in range(n)}
    single={d.name for d in folder.iterdir() if d.is_dir() and (d/"predictions.csv").is_file()}
    singles=collections.defaultdict(dict)
    check(single<=set(stats),("standalone results",single-set(stats)))
    runs=collections.defaultdict(lambda: [[0]*len(labs) for _ in labs])
    seen=collections.defaultdict(set)
    gold={}
    total=0
    with (folder/"predictions.csv").open(encoding="utf8",newline="") as stream:
        rows=csv.DictReader(stream)
        check(rows.fieldnames[:4]==["id","gold","prediction","probability"],task+" header")
        for r in rows:
            k=(r["model"],r["seed"])
            idx,g,p,pv=check_row(r,labs,k)
            check(k in parts and idx not in seen[k],("unexpected or duplicate",k,idx))
            check(gold.setdefault(idx,g)==g,("gold mismatch",idx))
            seen[k].add(idx)
            runs[k][labs.index(g)][labs.index(p)]+=1
            if k[0] in single:
                singles[k[0]][idx]=(g,p,pv,k[1])
            total+=1
    check(set(parts)==set(runs)=={(m,s) for m,d in stats.items() for s in d},task+" runs")
    check(set(gold)==expected and [sum(v==c for v in gold.values()) for c in labs]==counts,task+" gold")
    m=root/f"checks/{task}_test_metadata.csv"
    if m.exists():
        meta=readcsv(m)
        check(len(meta)==n and {r["uid"]:r["gold"] for r in meta}==gold,"independent row metadata")
    for model,record in stats.items():
        values=[]
        for seed,r in record.items():
            k=model,seed
            check(seen[k]==expected,("coverage",k))
            check(r["confusion_matrix"]==runs[k] and r["labels"]==labs,("confusion",k))
            metrics,_,support=recalc(r)
            check(support==counts,("support",k))
            for key,val in metrics.items():eq(parts[k][key],val,(k,key))
            values.append(metrics)
        eq(tab[model]["runs"],len(values),model)
        for key in values[0]:
            s=[r[key] for r in values]
            eq(tab[model][key],statistics.mean(s),(model,key))
            eq(tab[model][key+"_sd"],statistics.pstdev(s),(model,key,"sd"))
    for name in single:
        direct=readcsv(folder/name/"predictions.csv")
        check(len(stats[name])==1 and len(direct)==n,name)
        found={}
        for r in direct:
            check(r["model"]==name and r["id"] not in found,"standalone "+name)
            ident,g,p,pv=check_row(r,labs,(name,r["seed"]))
            found[ident]=(g,p,pv,r["seed"])
        check(found==singles[name],name+" standalone vs combined")
        check(readj(folder/name/"metrics.json")==next(iter(stats[name].values())),name+" metrics")
    print(f"{task}: {len(stats)} models, {len(runs)} readouts, {n} labeled examples each, {total:,} decisions, {len(single)} standalone files.")
    if task=="qe":
        sel=readj(root/"tables/choice_main.json")
        score=tab[sel["winner"]+"_"+sel["key"]]
        print(f"Selected by validation: {score['name']}   Macro-F1 = {float(score['macro_f1']):.6f} +/- {float(score['macro_f1_sd']):.6f}")
        print("Representative seed:",sel["representative"])
        print("Gold rows / predicted columns:",next(iter(stats["main_representative"].values()))["confusion_matrix"])
    return total

def run(root):
    n=evaluate(root,"qe",308)+evaluate(root,"wgm",1720)
    audit=readj(root/"checks/audit.json")
    from verify_report import seven,regional,shift_account,extra_transfer,fold_extensions,original,allocation,shuffled
    for test in (seven,regional,shift_account,extra_transfer,fold_extensions,original,allocation,shuffled,extra_checks):
        test(root,preview=bool(audit["remaining"]))
    lexical(root)
    resource_use(root,preview=bool(audit["remaining"]))
    check(not audit.get("fixture"),"expected observed results")
    if audit["remaining"]:
        print("Partial results only. Pending training runs:",len(audit["remaining"]))
    print(f"Verified {n:,} labeled decisions. All reported probabilities, confusion matrices, class metrics and seed summaries agree.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",nargs="?",type=Path,default=Path(__file__).resolve().parent/"results")
    run(p.parse_args().path)

