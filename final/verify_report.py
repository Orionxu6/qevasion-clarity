"""Verify the public result snapshot using Python 3.11+ standard library only.

This checks hashes, class totals, scores, per-run prediction counts, direct mapping
and seed summaries. No source texts, gold rows, GPU or network are required.
A full row-by-row gold check is available in study.summarize after local training.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

def check(condition,detail):
    if not condition:
        raise ValueError(f"Verification failed: {detail}")

def eq(a,b,info,atol=2e-10):
    check(math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=atol),(info,a,b))

def divide(a,b):
    return a/b if b else 0.

def readj(f):
    return json.loads(f.read_text(encoding="utf8"))

def readcsv(f):
    with f.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))

def recalc(data):
    labs=data["labels"]
    cm=data["confusion_matrix"]
    k=len(labs)
    check(len(cm)==k and all(len(r)==k and min(r)>=0 and all(type(v)==int for v in r) for r in cm),"confusion matrix")
    actual=[sum(r) for r in cm]
    calls=[sum(r[i] for r in cm) for i in range(k)]
    tp=[cm[i][i] for i in range(k)]
    out={"accuracy":divide(sum(tp),sum(calls))}
    for i,lab in enumerate(labs):
        counts=data["per_class"][lab]
        eq(actual[i],counts["support"],lab)
        out[f"p_{i}"]=divide(tp[i],calls[i])
        out[f"r_{i}"]=divide(tp[i],actual[i])
        out[f"f1_{i}"]=divide(2*tp[i],actual[i]+calls[i])
        for key,full in (("p","precision"),("r","recall"),("f1","f1")):
            eq(out[f"{key}_{i}"],counts[full],lab+"/"+key)
    for key,full in (("p","precision"),("r","recall"),("f1","f1")):
        out["macro_"+key]=statistics.mean(out[f"{key}_{i}"] for i in range(k))
        eq(out["macro_"+key],data["macro_"+full],full)
    eq(out["accuracy"],data["accuracy"],"accuracy")
    return out,dict(zip(labs,calls)),actual

def distribution(row,names,prefix="p_"):
    p=[float(row[prefix+x]) for x in names]
    eq(sum(p),1.,"sum of probabilities",atol=2e-6)
    check(min(p)>=-1e-9 and max(p)<=1.000001,"probability range")
    return p,p.index(max(p))

def evaluate(path,task,n):
    report=path/task
    rows=readj(report/"metrics.json")
    file="qe_results" if task=="qe" else "wgm"
    output=readcsv(path/"tables"/(file+".csv"))
    support=[r for r in output if r.get("block","all")=="all"]
    summary={r["name"]:r for r in support}
    check(len(summary)==len(support),task+" duplicate settings")
    check(set(summary)==set(rows),task+" configuration list")
    runs=readcsv(path/"tables"/(file+"_runs.csv"))
    selected=[r for r in runs if r.get("block","all")=="all"]
    runs={(r["name"],r["seed"]):r for r in selected}
    check(len(runs)==len(selected),task+" duplicate readouts")
    view="main_representative" if task=="qe" else "w100_base_ensemble"
    example=[]
    calls=collections.defaultdict(collections.Counter)
    indices=collections.defaultdict(set)
    labs=["Clear Reply","Ambivalent","Clear Non-Reply"] if task=="qe" else ["compliance","refusal"]
    total=0
    with gzip.open(report/"predictions.csv.gz",mode="rt",encoding="utf8",newline="") as stream:
        it=csv.DictReader(stream)
        src=["Clear Reply","Ambivalent","Clear Non-Reply"]
        cols=["model","seed","row","prediction"]+["p_"+s for s in labs]
        if task=="wgm": cols+=["source_p_"+s for s in src]
        check(it.fieldnames==cols,"only approved result columns")
        for r in it:
            k=(r["model"],r["seed"])
            check(r["row"] not in indices[k],("duplicate",k,r["row"]))
            indices[k].add(r["row"])
            p,i=distribution(r,labs)
            if task=="wgm" and r["model"] in ("direct_lr","direct_single"):
                q,t=distribution(r,src,"source_p_")
                eq(p[1],q[2],"non-reply to refusal mass")
                eq(p[0],q[0]+q[1],"compliance mass",atol=1e-7 if r["model"]=="direct_single" else 2e-10)
                i=int(t==2)
            if r["model"]==view:
                example.append({key:t for key,t in r.items() if not key.startswith("source_p_")})
            check(labs[i]==r["prediction"],k)
            calls[k][labs[i]]+=1
            total+=1
    check(set(calls)==set(runs)=={(m,s) for m,z in rows.items() for s in z},task+" run list")
    if view in rows:
        check(len(example)==n and example==readcsv(report/"predictions.csv"),"standalone example "+task)
    refrows={f"{task}-{j:04d}" for j in range(1,n+1)}
    expected=[79,206,23] if task=="qe" else [1157,563]
    for m,values in rows.items():
        results=[]
        for seed,stats in values.items():
            key=m,seed
            check(indices[key]==refrows,("row keys",key))
            check(stats["labels"]==labs,("class order",key))
            metrics,labels,counts=recalc(stats)
            check(counts==expected,(key,counts,expected))
            check(all(calls[key][lab]==labels[lab] for lab in labs),("prediction totals",key))
            results.append(metrics)
            for col,val in metrics.items():eq(val,runs[key][col],(key,col))
        eq(summary[m]["runs"],len(values),m)
        for col in results[0]:
            a=[z[col] for z in results]
            eq(statistics.mean(a),summary[m][col],(m,col,"mean"))
            eq(statistics.pstdev(a),summary[m][col+"_sd"],(m,col,"population sd"))
    print(f"{task}: {len(rows)} settings, {len(calls)} readouts, {total:,} decisions. Scores and seed SDs agree.")
    return total

def seven(path,preview):
    p=path/"tables"
    if not (p/"seven_metrics.json").is_file() and preview:return
    metrics=readj(p/"seven_metrics.json")
    scores=readcsv(p/"seven_scores.csv")
    check(len(scores)==len(metrics),"seven-fold entries")
    seen=set()
    for r in scores:
        key="/".join(r[c] for c in ("source","arm","model","head","block"))
        check(key not in seen,key)
        seen.add(key)
        vals,_,n=recalc(metrics[key])
        eq(sum(n),r["rows"],key)
        eq(vals["macro_f1"],r["macro_f1"],key)
        eq(vals["accuracy"],r["accuracy"],key)
        if r["block"]=="all":
            eq(sum(n),308 if r["source"]=="external" else 3448,key)
    full=any(r["source"]=="external" for r in scores)
    arms=("row","group")
    lr=("lr_qa","lr_answer","lr_question")
    heads=("coarse","fine","hard","marginal")
    sizes=readcsv(p/"seven_sizes.csv")
    lengths={(r["arm"],int(r["fold"])):(int(r["train"]),int(r["val"])) for r in sizes}
    check(len(sizes)==14 and set(lengths)=={(a,k) for a in arms for k in range(1,8)},"all seven design folds")
    check(all(min(v)>0 and sum(v)==3448 for v in lengths.values()),"split sizes")
    folds=readcsv(p/"seven_folds.csv")
    means=readcsv(p/"seven_means.csv")
    expected={(arm,m,"coarse") for arm in arms for m in lr}
    if full:expected.update((a,m,h) for a in arms for m in ("fixed4","selected") for h in heads)
    def setkeys(rows):
        return {(r["arm"],r["model"],r["head"]) for r in rows}
    check(len(means)==len(expected) and setkeys(means)==setkeys(folds)==expected,"complete fold summaries")
    for rec in folds:
        check(lengths.get((rec["arm"],int(rec["fold"])))==(int(rec["fit"]),int(rec["val"])),"fold train/test counts")
        check(0<=float(rec["macro_f1"])<=1 and 0<=float(rec["accuracy"])<=1,"within-fold metrics")
    for r in means:
        fs=[f for f in folds if all(f[k]==r[k] for k in ("arm","head","model"))]
        goal=7 if r["model"].startswith("lr_") else 3
        check(len(fs)==goal==int(r["folds"]) and sorted(int(x["fold"]) for x in fs)==list(range(1,goal+1)),"observed fold counts")
        if goal==7:check(sum(int(f["val"]) for f in fs)==3448,"lexical coverage")
        for metric in ("accuracy","macro_f1"):
            v=[float(f[metric]) for f in fs]
            eq(statistics.mean(v),r[metric],metric)
            eq(statistics.pstdev(v),r[metric+"_sd"],metric)
    expected_panels={("pool",a,m,"coarse",b) for a in arms for m in lr
                     for b in ("all","no_shared_answer","row_shared_answer","no_shared_pair")}
    if full:
        expected_panels.update(("external",a,m,h,b) for a in arms for m in ("first","full")
                               for h in heads for b in ("all","multi","unseen"))
    check(seen=={"/".join(u) for u in expected_panels},"seven-fold panel identities")
    def key(r):
        return tuple(r[k] for k in ("source","arm","model","head","block"))
    def stats(k):
        return recalc(metrics["/".join(k)])[0]
    sizes_by_block={("pool","all"):(3448,287),("pool","no_shared_answer"):(1256,225),
                    ("pool","row_shared_answer"):(2109,253),("pool","no_shared_pair"):(3306,286),
                    ("external","all"):(308,56),("external","unseen"):(190,17),("external","multi"):(101,31)}
    panels={key(r):r for r in scores}
    pairs={}
    for lhs in expected_panels:
        source,arm,model,head,block=lhs
        r=panels[lhs]
        check((int(r["rows"]),int(r["groups"]))==sizes_by_block[source,block],lhs)
        if arm=="row":pairs[lhs,"row_minus_group"]=(source,"group",model,head,block)
        if model=="full":pairs[lhs,"full_minus_first"]=(source,arm,"first",head,block)
        if head=="marginal":pairs[lhs,"marginal_minus_hard"]=(source,arm,model,"hard",block)
    tests=readcsv(p/"seven_comparisons.csv")
    check(len(tests)==len(pairs) and {(key(r),r["comparison"]) for r in tests}==set(pairs),"pair identities")
    for row in tests:
        left=key(row)
        right=pairs[left,row["comparison"]]
        a,b=stats(left),stats(right)
        n,g=sizes_by_block[left[0],left[4]]
        check((int(row["n"]),int(row["groups"]),int(row["draws"]))==(n,g,10000),"paired denominator")
        for name,field in [("macro","macro_f1"),("acc","accuracy")]+[(f"f1_{i}",f"f1_{i}") for i in range(9 if left[3]=="fine" else 3)]:
            eq(a[field],row[name+"_a"],left)
            eq(b[field],row[name+"_b"],right)
            eq(a[field]-b[field],row[name+"_delta"],"paired delta")
            check(-1<=float(row[name+"_lo"])<=float(row[name+"_hi"])<=1,"paired bounds")
        win,loss,changed=[int(row[f]) for f in ("improved","worsened","changed")]
        check(win>=0 and loss>=0 and win+loss<=changed<=n,"paired changes")
        eq(win-loss,n*float(row["acc_delta"]),"paired accuracy identity")
        if row["comparison"]=="full_minus_first":
            check(changed==int(panels[left]["n_changed"])==int(panels[right]["n_changed"]),"first-only changes")
    for arm,n,v,qp in [("row",3422,2192,142),("group",0,83,0)]:
        f=[a for a in sizes if a["arm"]==arm]
        for col,t in [("val",3448),("same_source",n),("same_response",v),("same_pair",qp)]:
            eq(sum(int(a[col]) for a in f),t,"seven-fold overlap")
    if full or not preview:
        audit=readj(path/"checks"/"seven.json")
        check(audit["paired_intervals"]==len(tests)==72,"seven-fold comparisons")
        eq(audit["training_runs"],6,"completed neural models")
        check(audit["executed_folds"]==[1,2,3] and audit["complete_neural_oof"] is False and audit["design_folds"]==7,"partial neural design")
        check(all(r["model"].startswith("lr_") for r in scores if r["source"]=="pool"),"no complete neural OOF")
        check(len(scores)==72 and len(folds)==90,"panel coverage")
        eq(audit["metrics"],len(metrics),"number of panels")
        eq(audit["cpu_control_runs"],42,"linear folds")
        schedule=readcsv(p/"seven_schedule.csv")
        check(len(schedule)==6 and {(v["arm"],int(v["fold"])) for v in schedule}==
              {(a,f) for a in ("row","group") for f in (1,2,3)},"observed neural runs")
        for v in schedule:
            k=int(v["fold"])
            check(int(v["seed"])==42+k and lengths[v["arm"],k]==(int(v["fit"]),int(v["val"])),"fold schedule")
            check(int(v["steps"])==math.ceil(int(v["fit"])/8)*int(v["stop"]),"seven-fold updates")
        eq(sum(int(v["stop"]) for v in schedule),audit["val_snapshots"],"seven-fold history")
        check(all(4<=int(v["stop"])<=15 and 1<=int(v["chosen"])<=int(v["stop"]) for v in schedule),
              "seven-fold stopping")
    print(f"Seven-fold check: {len(scores)} confusion matrices plus fold means and overlaps.")

def binary_measures(a,b,c,d):
    n=a+b+c+d
    result={"accuracy":divide(a+d,n)}
    for prefix,values in (
            ("p",(divide(a,a+c),divide(d,b+d))),("r",(divide(a,a+b),divide(d,c+d))),
            ("f1",(divide(2*a,2*a+b+c),divide(2*d,2*d+b+c)))):
        result["macro_"+prefix]=statistics.mean(values)
        for i,val in enumerate(values):result[f"{prefix}_{i}"]=val
    return result

def frozen_sizes(path):
    p=path/"tables"
    sizes=readcsv(p/"frozen_sizes.csv")
    pairs={(int(r["draw"]),int(r["prompts"])):int(r["rows"]) for r in sizes}
    check(len(sizes)==48 and set(pairs)=={(i,q) for i in range(2700,2712) for q in (8,32,128,512)},
          "frozen training draws")
    for r in sizes:
        eq(pairs[int(r["draw"]),int(r["prompts"])],r["rows"],"frozen sample count")
        check(0<int(r["refusals"])<int(r["rows"]) and int(r["rows"])>=int(r["prompts"]) and
              0<=int(r["mixed"])<=min(int(r["prompts"]),int(r["refusals"]),int(r["rows"])-int(r["refusals"])),
              "frozen sample composition")
    for i in range(2700,2712):
        count=[pairs[i,q] for q in (8,32,128,512)]
        check(count==sorted(set(count)),"nested sample sizes")
    return pairs


def regional(path,preview=False):
    """Independently reconstruct the 32 regional evaluations from aggregate cells."""
    p=path/"tables"
    if preview and not (p/"position.csv").exists(): return
    meta={"qe":(2276,269,52,[64,190,15]),"wgm":(29171,1535,1535,[1144,391])}
    kinds=("begin","center","end","full")
    cells={}
    for r in readcsv(p/"position.csv"):
        t,u,v=r["task"],r["trained"],r["visible"]
        key=(t,u,v)
        check(t in meta and u in kinds and v in kinds and key not in cells,key)
        m,n,g,actual=meta[t]
        check([int(r[h]) for h in ("fit","test","groups")]==[m,n,g],key)
        k=len(actual)
        z=[[float(r[f"m{i}{j}"]) for j in range(k)] for i in range(k)]
        check(all(y>=0 and y.is_integer() for x in z for y in x) and list(map(sum,z))==actual,key)
        check(0<int(r["vocab"])<=100000 and 0<int(r["iterations"])<3000,key)
        check(0<=float(r["active_mean"])<=(int(r["vocab"]) if v=="full" else 31),key)
        check(0<=int(r["zero"])<=n,key)
        eq(r["accuracy"],sum(z[i][i] for i in range(k))/n,key)
        for i in range(k):
            a=actual[i]; b=sum(row[i] for row in z); c=z[i][i]
            eq(r[f"p_{i}"],divide(c,b),key)
            eq(r[f"r_{i}"],divide(c,a),key)
            eq(r[f"f1_{i}"],divide(2*c,a+b),key)
        for col in ("p","r","f1"):
            eq(r["macro_"+col],statistics.mean(float(r[col+"_"+str(i)]) for i in range(k)),key)
        cells[key]=r
    check(len(cells)==32,"position coverage")
    seen=set()
    for r in readcsv(p/"position_comparisons.csv"):
        t,m,a,b=[r[q] for q in ("task","mode","a","b")]
        key=(t,m,a,b)
        check(t in meta and m in ("matched","fixed") and (a,b) in (("begin","end"),("begin","center"),("full","begin")) and key not in seen,key)
        seen.add(key)
        _,n,g,actual=meta[t]
        check([int(r[h]) for h in ("n","groups","draws","rng")]==[n,g,10000,20261227],key)
        u,v=[cells[t,seg if m=="matched" else "full",seg] for seg in (a,b)]
        for col in ["macro","acc"]+[f"f1_{j}" for j in range(len(actual))]:
            f={"macro":"macro_f1","acc":"accuracy"}.get(col,col)
            eq(u[f],r[col+"_a"],key);eq(v[f],r[col+"_b"],key)
            eq(float(u[f])-float(v[f]),r[col+"_delta"],key)
            check(-1<=float(r[col+"_lo"])<=float(r[col+"_hi"])<=1,key)
        gain,loss,moved=[int(r[c]) for c in ("gain","loss","switch")]
        eq((gain-loss)/n,r["acc_delta"],key)
        check(min(gain,loss)>=0 and gain+loss<=moved<=n,key)
        if t=="wgm":check(gain+loss==moved,key)
    check(len(seen)==12,"position contrasts")
    inter=readcsv(p/"position_interaction.csv")
    pairs=readcsv(p/"position_comparisons.csv")
    check(len(inter)==2 and {r["task"] for r in inter}==set(meta),"position cross-check")
    for r in inter:
        t=r["task"]
        x={v["mode"]:v for v in pairs if v["a"]=="begin" and v["b"]=="end" and v["task"]==t}
        check([int(r[h]) for h in ("n","groups","draws","rng")]==[*meta[t][1:3],10000,20261227],t)
        for col in ("macro","acc"):
            d=col+"_delta"
            eq(float(x["matched"][d])-float(x["fixed"][d]),r[d],(t,d))
            check(-2<=float(r[col+"_lo"])<=float(r[col+"_hi"])<=2,(t,d))
    print("Position: 32 matrices, 12 paired effects and 2 four-way contrasts agree.")

def shift_account(path,preview=False):
    """Recalculate the six-order mean by summing subsets with combinatorial weights."""
    p=path/"tables"
    if preview and not (p/"target_shift_runs.csv").is_file():return
    all_names={f"w{n}_{k}" for n in (10,30,100) for k in ("qa","answer","base","warm")}
    allrows=[r for r in readcsv(p/"wgm_runs.csv") if r["name"] in all_names]
    tests={(r["name"],r["seed"],r["block"]):r for r in allrows}
    check(len(allrows)==len(tests),"no duplicate target runs")
    def keyed(filename,keys):
        data=readcsv(p/filename)
        indexed={tuple(r[k] for k in keys):r for r in data}
        check(len(indexed)==len(data),filename+" keys")
        return indexed
    levels=("all","ordinary","adversarial")
    seed_keys=("13","42","87")
    by=keyed("target_shift_runs.csv",("name","seed","block"))
    summary=keyed("target_shift.csv",("name","block"))
    pair=keyed("target_pairs_runs.csv",("name","seed"))
    pa=keyed("target_pairs.csv",("name",))
    names={n for n in all_names if all((n,s,"all") in tests for s in seed_keys)}
    if not preview:check(names==all_names,"all 12 transfer settings present")
    check(set(by)=={(n,s,b) for n in names for s in seed_keys for b in levels} and
          set(summary)=={(n,b) for n in names for b in levels} and
          set(pair)=={(n,s) for n in names for s in seed_keys} and
          set(pa)=={(n,) for n in names},"validation-test change coverage")
    counts={"val":{"all":(1891,1896),"ordinary":(955,954),"adversarial":(936,942)},
            "test":{"all":(1157,563),"ordinary":(578,335),"adversarial":(579,228)}}
    def validate_mean(t,rows,metrics):
        eq(t["runs"],len(rows),"number of paired seeds")
        for k in metrics:
            xs=[float(r[k]) for r in rows]
            eq(t[k],statistics.mean(xs),k+" mean")
            eq(t[k+"_sd"],statistics.pstdev(xs),k+" sd")
    factors=("prior","fpr","fnr")
    def measure(x):
        p,u,v=x
        return binary_measures((1-p)*(1-u),(1-p)*u,p*v,p*(1-v))["macro_f1"]
    def confusion(r,q):
        return tuple(int(r[q+"_"+k]) for k in ("tn","fp","fn","tp"))
    for key,r in by.items():
        n,s,group=key
        ref=tests[key]
        eq(r["epoch"],ref["selected"],"selected target epoch")
        rates=[]
        for q in ("val","test"):
            tn,fp,fn,tp=confusion(r,q)
            check(min(tn,fp,fn,tp)>=0 and (tn+fp,fn+tp)==counts[q][group],"binary class supports")
            est=[(fn+tp)/(tn+fp+fn+tp),fp/(tn+fp),fn/(tp+fn)]
            for lab,num in zip(factors,est):
                eq(r[q+"_"+lab],num,"target "+lab)
            results=binary_measures(tn,fp,fn,tp)
            eq(results["macro_f1"],r[q+"_macro_f1"],"target macro")
            if q=="test":
                for lab,num in results.items():eq(ref[lab],num,"target test "+lab)
            elif group=="all":eq(ref["val_f1"],results["macro_f1"],"target validation F1")
            rates.append(est)
            if group=="all":
                strata=[confusion(by[n,s,j],q) for j in levels[1:]]
                check(tuple(map(sum,zip(*strata)))==(tn,fp,fn,tp),"two disjoint strata")
        values=[measure([rates[(mask>>k)&1][k] for k in range(3)]) for mask in range(8)]
        eq(r["gap"],values[7]-values[0],"validation-test gap")
        eq(r["mix_only_f1"],values[1],"change prevalence only")
        for j,k in enumerate(factors):
            contribution=0.
            for mask in range(8):
                if mask&(1<<j):continue
                wt=(1/3,1/6,1/3)[mask.bit_count()]
                contribution+=wt*(values[mask|(1<<j)]-values[mask])
            eq(r["part_"+k],contribution,"component "+k)
    for (n,s),r in pair.items():
        m=int(r["n"])
        allval=by[n,s,"all"]
        eq(allval["epoch"],r["epoch"],"paired decisions use the same selected model")
        neg,inv,ok,pos,h,t=[int(r[z]) for z in ("both_negative","reversed_calls","correct","both_positive","higher","ties")]
        check(m==1819 and neg+inv+ok+pos==m and min(neg,inv,ok,pos,h,t)>=0 and h+t<=m,
              "disjoint validation pairs")
        actual=(neg+ok,inv+pos,neg+inv,ok+pos)
        check(all(v<=z for v,z in zip(actual,confusion(allval,"val"))),"paired confusion is a subset")
        eq(r["rank"],(h+t/2)/m,"within-pair ordering")
        eq(r["both_ok"],ok/m,"both validation responses classified correctly")
    keys=[q+"_"+k for q in ("val","test") for k in (*factors,"macro_f1")]
    keys+=["gap","mix_only_f1"]+["part_"+k for k in factors]
    for (n,b),r in summary.items():
        validate_mean(r,[by[n,s,b] for s in seed_keys],keys)
    for (n,),r in pa.items():
        eq(r["n"],1819,"pair count")
        validate_mean(r,[pair[n,s] for s in seed_keys],["both_ok","rank"])
    lengths=keyed("target_by_length_runs.csv",("name","seed","metric"))
    means=keyed("target_by_length.csv",("name","metric"))
    expected={"fpr":(1891,1157,1428,1079,898,475),"fnr":(1896,563,1419,545,520,219)}
    check(set(lengths)=={(n,s,g) for n in names for s in seed_keys for g in expected} and
          set(means)=={(n,g) for n in names for g in expected},"response-length control coverage")
    for r in list(lengths.values())+list(means.values()):
        support=tuple(int(r[k]) for k in ("n_val","n_test","covered_val","covered_test","mass","lengths"))
        check(support==expected[r["metric"]],"response-length strata")
    for (n,s,metric),r in lengths.items():
        base=by[n,s,"all"]
        eq(base["epoch"],r["epoch"],"length check/model epoch")
        v,t,cv,ct,m,_=expected[metric]
        for q,rows in (("val",v),("test",t)):
            eq(base[q+"_"+metric],r[q+"_rate"],metric+" rate")
            eq(r[q+"_err"],base[q+"_"+metric[:2]],"error count")
            eq(float(r[q+"_err"])/rows,r[q+"_rate"],"conditional errors")
            x=float(r["matched_"+q+"_errors"])
            check(-1e-10<=x<=min(m,int(r[q+"_err"]))+1e-10,"matched mass")
            eq(x/m,r["matched_"+q],"matched error")
        mix=float(r["observed_val_errors_at_test_mix"])
        check(0<=mix<=ct,"shared counts")
        eq(mix/t,r["lower"],"fill missing lengths with zero")
        eq((mix+t-ct)/t,r["upper"],"fill missing lengths with one")
        eq(float(r["test_rate"])-float(r["upper"]),r["test_minus_upper"],"gap relative to fill")
        eq(float(r["matched_test"])-float(r["matched_val"]),r["matched_difference"],"matched rate difference")
    for (n,g),r in means.items():
        validate_mean(r,[lengths[n,s,g] for s in seed_keys],["val_rate","test_rate","lower","upper",
                      "matched_val","matched_test","matched_difference","test_minus_upper"])
    print(f"Response lengths: {len(lengths)} conditional error-rate checks.")
    print(f"Validation/test decomposition: {len(by)} changes plus {len(pair)} matched-response checks.")

def extra_transfer(path,preview):
    p=path/"tables"
    if preview and not (p/"frozen.csv").is_file():return
    def binary(rows):
        for row in rows:
            a,b,c,d=[int(row[k]) for k in ("tn","fp","fn","tp")]
            total=a+b+c+d
            eq(total,int(row.get("n",1720)),"test size")
            eq(b+d,row["called"],"positives")
            check(min(a,b,c,d)>=0 and (a+b,c+d)=={1720:(1157,563),1710:(1156,554)}[total],"target support")
            for key,measure in binary_measures(a,b,c,d).items():
                eq(measure,row[key],key)
    def aggregate(a,b,keys,counts):
        groups=collections.defaultdict(list)
        for row in a:groups[tuple(row[k] for k in keys)].append(row)
        check(len(b)==len(groups),"number of groups")
        for row in b:
            k=tuple(row[h] for h in keys)
            obs=groups.pop(k)
            check(len(obs)==int(row["runs"]) and len(obs) in counts,k)
            for metric in binary_measures(1,1,1,1):
                xs=[float(x[metric]) for x in obs]
                eq(statistics.mean(xs),row[metric],k)
                eq(statistics.pstdev(xs),row[metric+"_sd"],k)
    def tolerance(prefix):
        runs=readcsv(p/f"{prefix}_runs.csv")
        draws=readcsv(p/f"{prefix}_draws.csv")
        means=readcsv(p/f"{prefix}.csv")
        check((len(runs),len(draws),len(means))==(528,336,28),"frozen runs")
        binary(runs)
        sizes=frozen_sizes(path)
        meta=readj(path/"checks/frozen.json")
        check(meta["classifiers"]==528 and meta["predictions"]==528*1720 and meta["draws"]==12
              and meta["test_rows"]==1720 and meta["prompts"]==5233,"frozen evaluation metadata")
        for r in runs+draws:
            eq(sizes[int(r["draw"]),int(r["prompts"])],r["rows"],"frozen training rows")
        desired={(model,seed,dr,n) for dr,n in sizes for model in
                 ("question","answer","qa","base_cls","base_mean","qe_cls","qe_mean")
                 for seed in ((13,42,87) if model.startswith("qe_") else (0,))}
        check({(r["model"],int(r["source_seed"]),int(r["draw"]),int(r["prompts"])) for r in runs}==desired,
              "frozen seeds and variants")
        aggregate(runs,draws,("model","prompts","draw"),{1,3})
        aggregate(draws,means,("model","prompts"),{12})
        pairs=readcsv(p/f"{prefix}_comparisons.csv")
        expected_pairs={("qe_cls","base_cls"),("qe_mean","base_mean"),("qe_cls","qa"),("qe_cls","answer"),
                        ("qa","answer"),("qe_mean","qe_cls"),("base_mean","base_cls")}
        check(len(pairs)==28 and {(int(r["prompts"]),r["a"],r["b"]) for r in pairs}==
              {(n,a,b) for n in (8,32,128,512) for a,b in expected_pairs},"frozen comparison coverage")
        for row in pairs:
            def pick(model):
                return {x["draw"]:float(x["macro_f1"]) for x in draws
                        if x["prompts"]==row["prompts"] and x["model"]==model}
            a,b=pick(row["a"]),pick(row["b"])
            check(a.keys()==b.keys() and len(a)==12,"matched draws")
            ds=[a[k]-b[k] for k in a]
            eq(statistics.mean(ds),row["delta"],"frozen contrast")
            eq(statistics.pstdev(ds),row["sd"],"frozen SD")
            eq(sum(v>0 for v in ds),row["win"],"frozen wins")
            eq(sum(v<0 for v in ds),row["loss"],"frozen losses")
            eq(len(ds),row["runs"],"paired draws")
            eq(min(ds),row["min_delta"],"minimum frozen gain")
            eq(max(ds),row["max_delta"],"maximum frozen gain")
        def sig(r):
            return tuple(r[k] for k in ("model","source_seed","draw","prompts"))
        byrun={sig(r):r for r in runs}
        questions=readcsv(p/f"{prefix}_questions.csv")
        check(len(questions)==48 and all(q["model"]=="question" and all(v==byrun[sig(q)][k] for k,v in q.items() if k not in ("mixed_equal","fully_equal")) for q in questions),"prompt only rows")
        for q in questions:
            check((q["fully_equal"]=="True")== (int(q["mixed_equal"])==int(q["prompts"])),"pair balance")
        return byrun
    data=tolerance("frozen")
    if (p/"tight.csv").exists():
        new=tolerance("tight")
        check(data.keys()==new.keys(),"shared probe design")
        for k,r in new.items():
            t=data[k]
            check(float(r["tol"])==1e-8 and 0<=int(r["iteration"])<3000,k)
            check(all(0<=float(r[i])<1e5 for i in ("max_gradient","start_gradient")),k)
            if int(r["iteration"])==0:check(float(r["start_gradient"])<=1.0001e-8,k)
            check(all(t[i]==r[i] for i in ("dimensions","rows")),k)
            check(0<=float(r["max_shift"])<=1 and int(r["changed"])<=1720,k)
            check(int(r["gain"])+int(r["loss"])==int(r["changed"]) and min(int(r["gain"]),int(r["loss"]))>=0,k)
            check(int(r["gain"])-int(r["loss"])==int(r["tp"])+int(r["tn"])-int(t["tp"])-int(t["tn"]),k)
        print("Matched 528 additional fits under tighter stopping tolerance.")
    zero=readcsv(p/"zero_source_runs.csv")
    binary(zero)
    aggregate(zero,readcsv(p/"zero_source.csv"),("model","block"),{3})
    check(preview or (len(zero)==12 and {(z["model"],z["seed"],z["block"]) for z in zero}==
          {(m,s,b) for m in ("main","single") for s in ("13","42","87") for b in ("all","no_overlap")}),
          "source-only controls")
    print(f"Transfer check: {len(data)} frozen/lexical fits, {len(zero)//2} direct readouts.")

def fold_extensions(path,preview):
    p=path/"tables"
    if preview and not (p/"combined.csv").is_file():return
    meta=readj(path/"checks/combined.json")
    eq(meta["rows"],3448,"train pool")
    eq(meta["fold_passes"],35,"external members")
    eq(meta["systems"],10,"external systems")
    info=readcsv(p/"fold_inference.csv")
    members=["single","dual","hier","p2_single","first","chunk","repeat"]
    check(meta["members"]==members and meta["meta_models"]==2,"registered components")
    check(len(info)==35 and {(int(r["fold"]),r["mode"]) for r in info}==
          {(i,name) for i in range(5) for name in members},"external members")
    check(all(0<=float(r["replay_max_error"])<=1e-6 and int(r["test_rows"])==308 for r in info),"fold inference")
    eq(max(float(r["replay_max_error"]) for r in info),meta["max_outer_err"],"replay error",atol=1e-16)
    sizes={}
    for r in info:
        i=int(r["fold"])
        name=r["mode"]
        tag=f"p2_fold{i}_single_s42" if name=="p2_single" else f"fold{i}_{name}_s42"
        check(r["tag"]==tag and 1<=int(r["epoch"])<=5 and int(r["seed"])==42,"validation snapshot")
        check(r["rule"]==("marginal" if name=="hier" else "direct"),"readout")
        eq(sizes.setdefault(i,int(r["outer_rows"])),r["outer_rows"],"matching fold sizes")
    eq(sum(sizes.values()),3448,"fold coverage")
    counts={"combined":{"all":308,"unseen":190},"oof_windows":{"all":3448,"multi":989,"one":2459,"multi_complete":876}}
    reference={"combined":{"all":(56,[79,206,23]),"unseen":(17,[51,125,14])},
               "oof_windows":{"all":(287,[1052,2040,356]),"multi":(224,[271,683,35]),
                              "one":(244,[781,1357,321]),"multi_complete":(215,[250,594,32])}}
    windows=["first","chunk","repeat"]
    required=[("chunk","first"),("repeat","chunk")]
    checked=0
    for key,blocks in counts.items():
        names=members+["equal","stack","balanced"] if key=="combined" else windows
        pairs=required+([("balanced","equal"),("stack","equal"),("balanced","stack"),
                         ("balanced","first"),("equal","first"),("stack","first")] if key=="combined"
                        else [("repeat","first")])
        summaries=readcsv(p/(key+".csv"))
        byid={}
        for r in summaries:
            m=[[int(r[f"cm{i}{j}"]) for j in range(3)] for i in range(3)]
            n=[sum(row) for row in m]
            calls=[sum(row[j] for row in m) for j in range(3)]
            eq(sum(n),blocks[r["block"]],"confusion support")
            eq(sum(n),r["n"],"row count")
            check(min(min(line) for line in m)>=0 and (int(r["groups"]),n)==reference[key][r["block"]],
                  "group count and class support")
            for code,values in [("p",[divide(m[i][i],calls[i]) for i in range(3)]),
                                ("r",[divide(m[i][i],n[i]) for i in range(3)]),
                                ("f1",[divide(2*m[i][i],n[i]+calls[i]) for i in range(3)])]:
                for i,v in enumerate(values):eq(v,r[f"{code}_{i}"],"per-class "+code)
                eq(statistics.mean(values),r["macro_"+code],"macro "+code)
            eq(sum(m[i][i] for i in range(3))/sum(n),r["accuracy"],"accuracy")
            byid[r["block"],r["model"]]=r
            checked+=1
        check(len(summaries)==len(byid) and set(byid)=={(g,n) for g in blocks for n in names},"fold panels")
        diff=readcsv(p/("combined_comparisons.csv" if key=="combined" else "oof_window_comparisons.csv"))
        check(len(diff)==len(pairs)*len(blocks) and {(r["block"],r["a"],r["b"]) for r in diff}==
              {(g,a,b) for g in blocks for a,b in pairs},"registered fold comparisons")
        for row in diff:
            a=byid[row["block"],row["a"]]
            b=byid[row["block"],row["b"]]
            for field,metric in (("macro","macro_f1"),("acc","accuracy"),*((f"f1_{i}",f"f1_{i}") for i in range(3))):
                eq(a[metric],row[field+"_a"],"reference A")
                eq(b[metric],row[field+"_b"],"reference B")
                eq(float(a[metric])-float(b[metric]),row[field+"_delta"],field+" difference")
                check(-1<=float(row[field+"_lo"])<=float(row[field+"_hi"])<=1,"ordered intervals")
            eq(row["n"],a["n"],"paired count")
            eq(row["groups"],a["groups"],"paired groups")
            partition=[int(row[t]) for t in ("corrected","lost","changed_wrong","both_correct","both_wrong_same")]
            check(min(partition)>=0 and sum(partition)==int(row["n"]),"change partition")
            for z,wins in zip((a,b),partition[:2]):
                eq(wins+partition[3],sum(int(z[f"cm{i}{i}"]) for i in range(3)),"correct count")
            eq(int(row["corrected"])-int(row["lost"]),float(row["acc_delta"])*int(row["n"]),"net correct")
    eq(checked,32,"grouped panels")
    print("Five-fold check: 35 inference runs, 32 panels and matched comparisons.")

def original(path,preview):
    p=path/"tables"
    if preview and not (p/"origin_overall.csv").is_file():return
    def check_schedule(prefix):
        schedules=readcsv(p/f"{prefix}_schedule.csv")
        history=readcsv(p/f"{prefix}_validation.csv")
        by_seed={(v["mode"],int(v["seed"])):v for v in schedules}
        check(len(by_seed)==len(schedules)==6 and len(history)==30,"historical run count")
        for mode,k in (("clarity",3),("strategy",9)):
            support=None
            for seed in (13,42,87):
                trace=[v for v in history if v["mode"]==mode and int(v["seed"])==seed]
                check([int(v["epoch"]) for v in trace]==[1,2,3,4,5],"historical epoch order")
                eq(9215 if prefix=="origin" else 580,by_seed[mode,seed]["updates"],"optimizer updates")
                for r in trace:
                    cm=list(map(int,r["confusion"].split()))
                    check(int(r["classes"])==k and len(cm)==k*k and min(cm)>=0,"historical validation shape")
                    check(int(r["n"])==sum(cm)==345 and 0<float(r["train_loss"])<1000,"validation support")
                    truth=[sum(cm[j*k:(j+1)*k]) for j in range(k)]
                    calls=[sum(cm[j::k]) for j in range(k)]
                    if support is None:support=truth
                    check(support==truth and max(calls)==int(r["max_count"]),"historical label counts")
                    eq(sum(a>0 for a in calls),r["predicted_classes"],"historical classes predicted")
                    mf=statistics.mean(divide(2*cm[j*k+j],truth[j]+calls[j]) for j in range(k))
                    eq(mf,r["macro_f1"],"historical validation F1")
                eq(mf,by_seed[mode,seed]["final_val"],"historical final epoch")
        runs=readcsv(p/f"{prefix}_overall_runs.csv")
        groups=collections.defaultdict(list)
        for r in runs:
            k=int(r["classes"])
            cells=list(map(int,r["confusion"].split()))
            check(len(cells)==k*k and min(cells)>=0,"confusion shape")
            eq(sum(cells),r["n"],"historical support")
            total=0
            for j in range(k):
                tp=cells[k*j+j]
                hit=divide(2*tp,sum(cells[j*k:(j+1)*k])+sum(cells[j::k]))
                eq(hit,r[f"f1_{j}"],"class F1")
                total+=hit
            eq(total/k,r["macro_f1"],"historical macro score")
            groups[r["view"],r["rule"],r["block"]].append(total/k)
        check(len(groups)==48,"historical summary")
        means={}
        for r in readcsv(p/f"{prefix}_overall.csv"):
            means[r["view"],r["rule"],r["block"]]=float(r["macro_f1"])
            g=groups.pop((r["view"],r["rule"],r["block"]))
            check(len(g)==3,"historical seeds")
            eq(statistics.mean(g),r["macro_f1"],"historical mean")
            eq(statistics.pstdev(g),r["macro_f1_sd"],"historical seed SD")
        check(not groups,"missing settings")
        within=readcsv(p/f"{prefix}_comparisons.csv")
        check(len(within)==48,"truncation comparisons")
        for r in within:
            av,ak=r["a"].split("_",1)
            bv,bk=r["b"].split("_",1)
            left=means[av,ak,r["block"]]
            right=means[bv,bk,r["block"]]
            eq(left-right,r["macro_delta"],"within schedule paired contrast")
            check(float(r["gain"])+float(r["loss"])<=float(r["changed"])+1e-8,"changed judgments")
        return means
    micro=check_schedule("origin")
    if (p/"accum_overall.csv").exists():
        accumulated=check_schedule("accum")
        summary=readj(path/"checks/accum.json")
        check(summary["training_runs"]==6 and summary["fixed_epoch"]==5 and summary["snapshots"]==48,"accum audit")
        paired=readcsv(p/"accum_between.csv")
        seen=set()
        for r in paired:
            k=(r["view"],r["rule"],r["block"])
            eq(micro[k],r["macro_b"],k)
            eq(accumulated[k],r["macro_a"],k)
            eq(accumulated[k]-micro[k],r["macro_delta"],k)
            eq(int(r["n"]),{"all":308,"long":134,"absent":126}[k[-1]],k)
            seen.add(k)
        check(len(paired)==len(seen)==36,"accumulation pairs")
        print("Six gradient accumulation controls, 30 validation rounds, and 36 cross-schedule comparisons.")
    limits=readcsv(p/"input_limits.csv")
    counts=readcsv(p/"input_histogram.csv")
    for r in limits:
        subset=[v for v in counts if v["input"]==r["input"] and v["block"]==r["block"]]
        gs=[tuple(int(v[j]) for j in "can") for v in subset for _ in range(int(v["groups"]))]
        eq(len(gs),r["distinct"],"input count")
        n=sum(sum(g) for g in gs)
        acc=sum(max(g) for g in gs)
        eq(n,r["rows"],"input rows")
        eq(n-acc,r["min_wrong"],"unavoidable mistakes")
        eq(acc/n,r["acc_max"],"accuracy ceiling")
        eq(int(r["f1_num"])/int(r["f1_den"]),r["macro_f1_max"],"F1 as fraction")
        # Independent enumeration on the 3-field encodings. Ignore assignment
        # order, keeping unique prediction totals and true positives instead.
        if r["input"] in ("right","keep","mask"):
            pure=[g for g in gs if max(g)==sum(g)]
            init=tuple(map(sum,zip(*pure)))
            states={init+init}
            for g in gs:
                if max(g)==sum(g):continue
                states={tuple(s[j]+(sum(g) if j==i else g[i] if j==i+3 else 0) for j in range(6))
                       for s in states for i in range(3)}
            gold=list(map(sum,zip(*gs)))
            top=max(sum(divide(2*s[j+3],s[j]+gold[j]) for j in range(3))/3 for s in states)
            eq(top,r["macro_f1_max"],"macro-F1 ceiling")
    print("Historical encoder check: 30 validation rounds, 48 test panels plus exact three-field input limits.")

def allocation(path,preview):
    if preview and not (path/"tables/alignment_runs.csv").is_file():return
    def table(name):
        return readcsv(path/f"tables/alignment{name}.csv")
    vals=collections.defaultdict(list)
    for z in table("_runs"):
        name=z["source"],z["block"],z["name"]
        den=[int(float(z[f"denominator_{j}"])) for j in range(3)]
        check(sum(den)==2*int(z["n"]),name)
        v={}
        for attr,method in (("actual","hits"),("expected","expected_hits"),("upper","upper_hits")):
            hits=[float(z[f"{method}_{j}"]) for j in range(3)]
            check(all(0<=2*h<=d+1e-9 for h,d in zip(hits,den)),name)
            v["macro_"+attr]=statistics.mean(divide(2*h,d) for h,d in zip(hits,den))
            v["acc_"+attr]=sum(hits)/int(z["n"])
        for metric in ("macro_","acc_"):
            v[metric+"gain"]=v[metric+"actual"]-v[metric+"expected"]
            v[metric+"room"]=v[metric+"upper"]-v[metric+"actual"]
            check(v[metric+"room"]>=-1e-10 and v[metric+"upper"]>=v[metric+"expected"]-1e-10,name)
            if name[2]=="lr_answer" or (name[1]=="equal_prefix" and name[2]=="answer_direct"):
                eq(v[metric+"gain"],0,name)
                eq(v[metric+"room"],0,name)
        for k,vv in v.items():eq(z[k],vv,name)
        vals[name].append(v)
    required={("test","all"),("test","equal_prefix"),("oof","all"),("oof","uncut_unseen")}
    have={k[:2] for k in vals}
    check(have==required or (preview and have==required-{("test","equal_prefix")}),"assignment settings")
    summaries={}
    qe={v["name"]:v for v in readcsv(path/"tables/qe_results.csv")}
    for z in table(""):
        key=z["source"],z["block"],z["name"]
        check(key not in summaries and len(vals[key])==int(z["runs"]),key)
        summaries[key]=z
        for col in vals[key][0]:
            num=[v[col] for v in vals[key]]
            eq(z[col],statistics.mean(num),key)
            eq(z[col+"_sd"],statistics.pstdev(num),key)
        if key[:2]==("test","all") and key[2] in qe:
            eq(z["macro_actual"],qe[key[2]]["macro_f1"],key)
            eq(z["acc_actual"],qe[key[2]]["accuracy"],key)
    check(set(summaries)==set(vals),"allocation summaries")
    for z in table("_comparisons"):
        for m in ("macro","acc"):
            def g(k):
                return 0 if k=="zero" else float(summaries[z["source"],z["block"],k][m+"_gain"])
            eq(g(z["a"])-g(z["b"]),z[m+"_delta"],"allocation gain")
            check(float(z[m+"_lo"])<=float(z[m+"_hi"]),"allocation interval")
    print(f"Within-answer diagnostic: checked {len(vals)} sets of class totals and score changes.")

def shuffled(path,preview):
    p=path/"tables"
    if preview and not (p/"shuffle.csv").exists():return
    info=readj(path/"checks/shuffle.json")
    check(info["usable"]==296 and info["interviews"]==40 and info["fits"]==21,"question permutation")
    items=collections.defaultdict(list)
    for row in readcsv(p/"shuffle_runs.csv"):
        mat=[[int(row[f"c_{i}_{j}"]) for j in range(3)] for i in range(3)]
        total=sum(map(sum,mat))
        diag=sum(mat[k][k] for k in range(3))
        check(total==int(row["n"])==(info["usable"] if row["block"]=="all" else info["matched"]),"matched samples")
        eq(total-diag,row["flips"],"flips")
        eq(1-diag/total,row["flip"],"flip rate")
        check(0<=float(row["variation"])<=1.000001,"distance")
        if row["name"] in ("answer_direct","lr_answer"):
            check(total==diag and float(row["variation"])<1e-7,"answer-only control")
        if row["name"]=="lr_question" and row["block"]=="all":
            check(list(map(sum,mat))==list(map(sum,zip(*mat))),"permutation of question-only decisions")
        items[row["name"],row["block"]].append(row)
    sums=readcsv(p/"shuffle.csv")
    check(len(items)==len(sums)==(27 if info["has_paraphrases"] else 9),"cross-interview summaries")
    for z in sums:
        rows=items[z["name"],z["block"]]
        check(len(rows)==int(z["runs"]),"shuffle repeats")
        for k in ("flips","flip","variation"):
            values=[float(t[k]) for t in rows]
            eq(z[k],statistics.mean(values),k)
            eq(z[k+"_sd"],statistics.pstdev(values),k+" sd")
    print(f"Question permutation: {len(items)} panels, sensitivity only, no counterfactual gold.")

def baseline_rebuild(path):
    f=path/"checks/baseline_rebuild.json"
    # An optional cross-run record cannot be produced by a single command-line run.
    if not f.is_file():return
    rec=readj(f)
    check(rec["different_venv"] is True and rec["dependency_freezes_equal"] is True,"independent Python environments")
    check(len(set(rec["prepared_at"]))==len(rec["prepared_at"])==2,"two preparation times")
    d=path/("environment" if (path/"environment").is_dir() else "env")
    split={s.split()[1]:s.split()[0] for s in (d/"all_splits.sha256").read_text().splitlines() if s.strip()}
    check(len(split)==8,"split count")
    q={f"results/qevasion/{tag}/predictions_{p}.csv":n for tag in
       ["majority","tfidf_ng11_bal","tfidf_ng11_none","tfidf_ng12_bal","tfidf_ng12_none"]
       for p,n in [("test",308),("val",522)]}
    q.update({f"results/transfer/{tag}_predictions_test.csv":1720 for tag in ["majority","direct_tfidf","retrain_tfidf"]})
    q["results/transfer/retrain_tfidf_predictions_val.csv"]=1000
    rows=rec["files"]
    check(rec["matched"]==len(rows)==22 and {x["file"] for x in rows}==set(split)|set(q),"baseline files")
    for x in rows:
        name=x["file"]
        digest=x["original_sha256"]
        check(digest==x["repeat_sha256"] and len(digest)==64 and all(c in "0123456789abcdef" for c in digest),name)
        if name in split:
            check(x["kind"]=="split" and digest==split[name] and "rows" not in x,name)
        else:
            check(x["kind"]=="predictions" and x["rows"]==q[name],name)
            local=path/Path(name).relative_to("results")
            if local.is_file():check(hashlib.sha256(local.read_bytes()).hexdigest()==digest,name)
    check(sum(x.get("rows",0) for x in rows)==rec["prediction_records"]==sum(q.values())==10310,"repeated predictions")
    print("Two environments: 8 split digests and 14 prediction digests agree (10,310 decisions).")

def resource_use(path,preview):
    if preview and not (path/"tables/compute_runs.csv").exists():return
    rows=readcsv(path/"tables/compute_runs.csv")
    groups=readcsv(path/"tables/compute_groups.csv")
    counts=collections.Counter(r["family"] for r in rows)
    winner=readj(path/"tables/choice_main.json")["winner"] if (path/"tables/choice_main.json").exists() else "first"
    expected={"core":27,"paired":9,"standard_folds":15,"pair_folds":15,"window_folds":15,
              "source":6*len({"single","dual",winner}),"scale":7,"transfer":19,"origin":6,"seven":6}
    if preview:check(all(0<n<=expected.get(k,0) for k,n in counts.items()),"partial fit counts")
    else:check(counts==expected,"per-family fit counts")
    check(len(set((r["family"],r["tag"]) for r in rows))==len(rows),"unique fits")
    seven_tags={f"{a}_fold{k}":42+k for a in ("row","group") for k in (1,2,3)}
    for r in rows:
        if r["family"]=="seven":
            check(seven_tags.get(r["tag"])==int(r["seed"]),"observed neural fold tag")
        else:
            check(int(r["seed"]) in (13,42,87) and r["tag"].endswith("_s"+r["seed"]),"seed/tag mismatch")
    check(len(set((r["family"],r["device"]) for r in groups))==len(groups),"unique device groups")
    check(sum(int(g["runs"]) for g in groups)==len(rows),"device counts")
    check(all(float(r["wall_sec"])>0 and float(r["peak_allocated_MiB"])>0 for r in rows),"compute data")
    for g in groups:
        a=[r for r in rows if r["family"]==g["family"] and r["device"]==g["device"]]
        check(len(a)==int(g["runs"])>0 and sum(int(r["epochs"]) for r in a)==int(g["epochs"]),"epochs")
        eq(sum(float(r["wall_sec"]) for r in a)/3600,g["hours"],"wall hours")
        eq(statistics.median(float(r["wall_sec"]) for r in a)/60,g["median_minutes"],"median time")
        eq(max(float(r["peak_allocated_MiB"]) for r in a)/1024,g["max_peak_GiB"],"peak allocated")
    print(f"Resource logs: {len(rows)} fits across {len(groups)} family/device groups.")

def lexical(path):
    baseline_rebuild(path)
    f=path/"checks/lexical_replay.json"
    if not f.is_file():return
    d=readj(f)
    for k,v in d.items():
        if "__" not in k:continue
        rows=v["folds"]
        check(len(rows)==v["files"]==42,k)
        check({(r["split"],r["fold"],r["view"]) for r in rows}==
              {(a,k,t) for a in ("row","group") for k in range(1,8) for t in ("qa","question","answer")},k)
        eq(sum(r["n"] for r in rows),20688,k)
        eq(sum(r["changed"] for r in rows),v["different_predictions"],k)
        eq(max(r["max_gap"] for r in rows),v["max_probability_gap"],k)
        check(all(r["changed"]==0 for r in rows if r["view"]=="question"),"unpruned question vocabulary")
    result=d["x86_wsl__x86_v3"]
    check(result["different_predictions"]==0 and result["max_probability_gap"]<1e-10,"controlled replay")
    print("Verified 42 lexical controls across two x86 hosts.")

def representation(path,preview=False):
    """Verify each linear classifier's confusion and the nested averaging order."""
    f=path/"checks/subspace.json"
    if preview and not f.exists():return
    check(f.is_file(),"Missing projection audit")
    p=path/"tables"
    info=readj(f)
    budgets=(8,32,128,512)
    variants=("full","span","residual","random","random_residual","base")
    contrasts=(("full","span"),("residual","span"),("full","residual"),("span","random"),
               ("residual","random_residual"),("full","base"))
    supplemental=("span","residual","random","random_residual")
    variants+=tuple("shared_"+x for x in supplemental)
    contrasts+=(("full","shared_residual"),("shared_residual","shared_span"),("full","shared_span"),
                ("shared_span","shared_random"),("shared_residual","shared_random_residual"))
    contrasts+=tuple(("shared_"+x,x) for x in supplemental)
    spec={(a,k) for a in variants for k in budgets}
    check(info["fits"]==1344 and info["shared_fits"]==576 and info["decisions"]==1720*1344,"subspace fit count")
    check(info["sources"]==3 and info["draws"]==12 and tuple(info["budgets"])==budgets and info["test"]==1720,
          "projection design")
    check(info["membership_hash"]==readj(path/"checks/frozen.json")["membership"]==
          "4d406a0abd4b99728ab648b73ade4d394fb337055fa12a57bd9a2b2d335c62c6","same training membership")
    sizes=frozen_sizes(path)
    geom=readcsv(p/"space_geometry.csv")
    check(sorted(int(r["seed"]) for r in geom)==[13,42,87],"projection seeds")
    for r in geom:
        eq(r["rank"],2,"projection rank")
        for key in ("orthogonality","energy_error","residual_logit_difference","reconstruction","probability_reconstruction"):
            check(0<=float(r[key])<1e-8,"projection "+key)
        check(0<=float(r["versus_fp16_mean"])<=float(r["versus_fp16_max"])<.02 and
              0<=int(r["versus_fp16_label_changes"])<=1720,"direct precision check")
    eq(max(float(r["reconstruction"]) for r in geom),info["max_reconstruction"],"geometry bound",atol=1e-18)
    raw=readcsv(p/"space_runs.csv")
    measurements=collections.defaultdict(list)
    scales=collections.defaultdict(dict)
    ids=set()
    for r in raw:
        name=r["variant"]
        check(float(r["scale"])>0 and 0<=float(r["projection_error"])<1e-9,"subspace scale or commutation")
        check(float(r["tol"])==1e-8 and 0<=float(r["max_grad"])<1e-4 and 0<=int(r["iterations"])<3000,
              "probe convergence")
        check(0<=int(r["ties"])<=int(r["near_ties"])<=1720,"probe probability ties")
        scales[(int(r["seed"]),int(r["draw"]),int(r["prompts"]))][name]=(float(r["scale"]),float(r["reference_rms"]))
        key=(name,int(r["prompts"]),int(r["draw"]))
        item=key+(int(r["seed"]),)
        check(item not in ids,"space repeated fit")
        ids.add(item)
        check(item[-1] in ((0,) if name=="base" else (13,42,87)),"space seed")
        a,b,c,d=[int(r["cm"+col]) for col in ("00","01","10","11")]
        check(min(a,b,c,d)>=0 and (a+b,c+d)==(1157,563),item)
        eq(r["train"],sizes[key[2],key[1]],"projection training rows")
        val=binary_measures(a,b,c,d)
        for k,v in val.items():eq(v,r[k],(item,k))
        measurements[key].append(val)
    check(len(ids)==1344 and len(measurements)==480,"space sample count")
    eq(max(float(r["projection_error"]) for r in raw),info["max_projection_error"],"projection bound",atol=1e-18)
    eq(max(float(r["max_grad"]) for r in raw),info["max_grad"],"largest gradient",atol=1e-16)
    eq(sum(int(r["iterations"])==0 for r in raw),info["zero_steps"],"zero-iteration fits")
    for field in ("ties","near_ties"):
        eq(sum(int(r[field]) for r in raw),info[field],"overall "+field)
    check(len(scales)==4*4*12,"scaling blocks")
    for (seed,draw,n),values in scales.items():
        ref=values["full" if seed else "base"][0]
        for name,(scale,full) in values.items():
            eq(full,ref,"training scale reference")
            if name.startswith("shared_"):eq(scale,ref,"common denominator")
        if seed:
            check(set(values)==set(variants)-{"base"},"paired directions")
            for a,b in (("span","residual"),("random","random_residual")):
                eq(values[a][0]**2+values[b][0]**2,ref**2,"orthogonal training variance")
    per=collections.defaultdict(dict)
    full_metrics=collections.defaultdict(list)
    for r in readcsv(p/"space_draws.csv"):
        k=(r["variant"],int(r["prompts"]),int(r["draw"]))
        vals=measurements.pop(k)
        check(len(vals)==(1 if k[0]=="base" else 3),k)
        eq(r["train"],sizes[k[2],k[1]],"seed-averaged training rows")
        for metric in vals[0]:
            value=statistics.mean(x[metric] for x in vals)
            eq(value,r[metric],(k,metric))
            full_metrics[k[:2],metric].append(value)
        per[k[:2]][k[-1]]=statistics.mean(x["macro_f1"] for x in vals)
    check(not measurements and set(per)==spec,"space draw consistency")
    scores=readcsv(p/"space_scores.csv")
    check(len(scores)==len(spec) and {(r["variant"],int(r["prompts"])) for r in scores}==spec,
          "space averaged score coverage")
    for r in scores:
        k=(r["variant"],int(r["prompts"]))
        group=per[k]
        check(sorted(group)==list(range(2700,2712)),k)
        eq(len(group),r["draws"],"projection draw count")
        counts=[sizes[draw,k[1]] for draw in group]
        eq(min(counts),r["min_train"],"projection minimum training rows")
        eq(max(counts),r["max_train"],"projection maximum training rows")
        for metric in binary_measures(1,1,1,1):
            values=full_metrics[k,metric]
            eq(statistics.mean(values),r[metric],(k,metric))
            eq(statistics.pstdev(values),r[metric+"_sd"],(k,metric))
    pair=readcsv(p/"space_comparisons.csv")
    check(len(pair)==60 and {(int(r["prompts"]),r["a"],r["b"]) for r in pair}==
          {(k,a,b) for k in budgets for a,b in contrasts},"space comparison coverage")
    for r in pair:
        n=int(r["prompts"])
        a,b=per[r["a"],n],per[r["b"],n]
        delta=[a[k]-b[k] for k in a]
        eq(statistics.mean(delta),r["macro_delta"],"space paired mean")
        eq(statistics.pstdev(delta),r["sd"],"space paired sd")
        eq(sum(x>1e-12 for x in delta),r["wins"],"space paired wins")
        eq(sum(abs(x)<=1e-12 for x in delta),r["ties"],"space paired ties")
        eq(len(delta),r["draws"],"space paired sample")
        eq(min(delta),r["min_delta"],"space paired min")
        eq(max(delta),r["max_delta"],"space paired max")
    print("Transfer subspaces: 1344 confusion matrices, 480 draw means, 60 contrasts and 576 shared scales.")

def validation_choices(path,preview=False):
    """Recover each winner from validation scores alone, with the declared tie order."""
    p=path/"tables"
    summary={r["name"]:r for r in readcsv(p/"qe_results.csv")}
    runs={(r["name"],r["seed"]):r for r in readcsv(p/"qe_results_runs.csv")}
    candidates={"main":["single_direct","weighted_direct","dual_direct","dual_marginal","fine_marginal",
                        "hier_marginal","first_direct","chunk_direct","repeat_direct"]}
    for family,names in candidates.items():
        fp=p/f"choice_{family}.json"
        if preview and not fp.exists():continue
        selection=readj(fp)
        rows=readcsv(p/f"validation_{family}.csv")
        check(family==selection["family"] and len(rows)==len(names)==len(selection["candidates"]),family)
        for name,c,r in zip(names,selection["candidates"],rows):
            check(r["family"]==family and name==r["mode"]+"_"+r["readout"]==c["mode"]+"_"+c["key"],name)
            check([s["seed"] for s in c["runs"]]==[13,42,87],name)
            for s in c["runs"]:
                seed=str(s["seed"])
                result=runs[name,seed]
                check(s["tag"]==f'{c["mode"]}_s{seed}' and 1<=s["epoch"]<=5 and
                      s["epoch"]==int(result["epoch"])==int(r["ep_"+seed]),name)
                eq(s["f1"],r["val_"+seed],name)
                eq(s["f1"],result["val_f1"],name)
            values=[s["f1"] for s in c["runs"]]
            for key,column,x in (("val_mean","val_f1",statistics.mean(values)),
                                 ("val_sd","val_f1_sd",statistics.pstdev(values))):
                eq(x,c[key],name)
                eq(x,r[key],name)
                eq(x,summary[name][column],name)
        best=max(selection["candidates"],key=lambda s:s["val_mean"])
        pick=max(best["runs"],key=lambda s:s["f1"])
        check((best["mode"],best["key"],pick["seed"])==
              (selection["winner"],selection["key"],selection["representative"]),family+" winner")
        for key in ("val_mean","val_sd"):eq(selection[key],best[key],family)
        one=runs[family+"_representative",str(pick["seed"])]
        ref=runs[best["mode"]+"_"+best["key"],str(pick["seed"])]
        for col in ref:
            if col not in ("name","seed"):eq(one[col],ref[col],(family,col))
        print(f"{family}: validation choice over {len(names)} candidates and representative seed agree.")

def paired_panels(path,preview=False):
    """Match each paired estimate to its two summaries. Intervals are recomputed in study.summarize."""
    p=path/"tables"
    def index(label,fields):
        data=readcsv(p/(label+".csv"))
        mapping={tuple(r[k] for k in fields):r for r in data}
        check(len(mapping)==len(data)>0,label+" duplicate or empty")
        return mapping
    def sampling(r,n,g):
        check((int(r["n"]),int(r["groups"]),int(r["draws"]),int(r["rng"]))==
              (int(n),int(g),10000,20261227),(r["a"],r["b"],"paired population"))
    def scalars(r,a,b,prefix=""):
        key=(r["a"],r["b"],prefix)
        eq(a,r[prefix+"a"],key)
        eq(b,r[prefix+"b"],key)
        base=prefix if prefix!="rate_" else ""
        eq(float(a)-float(b),r[base+"delta"],key)
        check(-1<=float(r[base+"lo"])<=float(r[base+"hi"])<=1,key)
    def summaries(name,fields,metrics,attributes):
        rows=index(name,fields)
        raw=index(name+"_runs",[*fields,"seed"])
        by_group=collections.defaultdict(list)
        for key,r in raw.items():by_group[key[:-1]].append(r)
        check(set(by_group)==set(rows),name+" groups")
        for key,r in rows.items():
            observations=by_group[key]
            check(int(r["runs"])==len(observations),key)
            if len(observations)==3:check({q["seed"] for q in observations}=={"13","42","87"},key)
            check(all(q[f]==r[f] for q in observations for f in attributes),key)
            for m in metrics:
                values=[float(o[m]) for o in observations]
                eq(statistics.mean(values),r[m],(key,m))
                eq(statistics.pstdev(values),r[m+"_sd"],(key,m))
        return rows,raw
    for short,table,classes,extra in (("qe","qe_slices",3,"interviews support_0 support_1 support_2"),
                                       ("wgm","wgm",2,"n_refusal")):
        keys={"macro":"macro_f1","acc":"accuracy",**{f"f1_{i}":f"f1_{i}" for i in range(classes)}}
        rows,_=summaries(table,["name","block"],keys.values(),["n",*extra.split()])
        comp=index(short+"_comparisons",["a","b","block"])
        if short=="qe":
            reference=index("qe_results",["name"])
            check(set(rows)=={(n,b) for (n,) in reference for b in
                  ("all","short","long","actual_one","actual_multi","fit_url","val_url","unseen_url","no_tie",
                   "fine_tie","unanimous_coarse","not_unanimous_coarse","unique_answer","shared_answer")},"QE slices")
            for (n,),full in reference.items():
                for metric in keys.values():eq(full[metric],rows[n,"all"][metric],(n,metric))
            if not preview:
                # Per-run data are kept for all seven completed single-head runs.
                # Matched contrasts always use the two common seeds. No third fit was imputed.
                check(not (p/"choice_scale.json").exists(),"no size winner")
                tags=[f"scale_{u}_single_direct" for u in ("base","large","mnli")]
                done={(tag,seed) for tag in tags for seed in ("13","42")}|{(tags[0],"87")}
                train={r["tag"] for r in readcsv(p/"compute_runs.csv") if r["family"]=="scale"}
                check(train=={tag.removesuffix("_direct")+"_s"+seed for tag,seed in done},"size fit set")
                main=index("qe_results_runs",["name","seed"])
                check({k for k in main if k[0].startswith("scale_")}==done,"size seeds")
                by=index("qe_slices_runs",["name","block","seed"])
                for name,seed in done:
                    for field in keys.values():
                        eq(main[name,seed][field],by[name,"all",seed][field],(name,seed,field))
                paired=index("matched_scale",["a","b","block"])
                check(set(paired)=={(a,b,k) for a,b in zip(tags[1:],tags[:2]) for k in ("all","unseen_url")},
                      "matched size contrasts")
                for (a,b,group),r in paired.items():
                    n,g=(308,56) if group=="all" else (190,17)
                    sampling(r,n,g)
                    check(r["seeds"]=="13+42","matched size seeds")
                    for stem,field in keys.items():
                        means=[statistics.mean(float(by[m,group,i][field]) for i in ("13","42")) for m in (a,b)]
                        scalars(r,*means,stem+"_")
                print("Sizes: all seven completed runs, four matched comparisons using seeds 13 and 42.")
        for (a,b,block),r in comp.items():
            x,y=rows[a,block],rows[b,block]
            check(all(x[k]==y[k] for k in ["n",*extra.split()]),(a,b,block))
            sampling(r,x["n"],x.get("interviews",x["n"]))
            for stem,field in keys.items():scalars(r,x[field],y[field],stem+"_")
        print(f"{short}: {len(rows)} subgroup scores and {len(comp)} paired contrasts agree.")
    if preview and not (p/"natural.csv").exists():return
    fields=["split","condition","same"]
    metrics="flip both one none both_n flip_n correct_flip row_acc answer_balanced".split()
    rows,raw=summaries("natural",[*fields,"name"],metrics,["n","answers","interviews"])
    sizes={("val","True"):(162,86,38),("val","False"):(105,68,32),
           ("test","True"):(97,61,31),("test","False"):(56,37,26)}
    for k,r in raw.items():
        n=int(r["n"])
        check((n,int(r["answers"]),int(r["interviews"]))==sizes[r["split"],r["same"]],k)
        check(all(0<=float(r[q])<=1 for q in metrics if not q.endswith("_n")),k)
        eq(sum(float(r[q]) for q in ("both","one","none")),1,k)
        for q in ("both","flip"):eq(n*float(r[q]),int(r[q+"_n"]),k)
        eq(r["correct_flip"],0 if r["same"]=="True" else r["both"],k)
        if r["condition"]=="equal_prefix" and r["name"] in ("lr_answer","answer_direct"):eq(r["flip"],0,k)
    contrasts=index("natural_differences",[*fields,"a","b"])
    for (*k,a,b),r in contrasts.items():
        x,y=rows[(*k,a)],rows[(*k,b)]
        sampling(r,x["n"],x["interviews"])
        scalars(r,x["both"],y["both"],"rate_")
    print(f"Question pairs: {len(raw)} model records and {len(contrasts)} paired effects agree.")


def extra_checks(path,preview=False):
    """Cross-check aggregate sensitivity bounds and stratified confusion matrices."""
    validation_choices(path,preview)
    paired_panels(path,preview)
    representation(path,preview)
    p=path/"tables"
    cert=path/"checks/fine_tie_certificate.json"
    if cert.exists():
        from fractions import Fraction
        obj=readj(cert)
        check(obj["ties"]==33 and obj["first_column_parent_mismatches"]==13,"tie split")
        check(obj["labels"]["same_parent"]=={"1":2,"2":18,"3":13},"eligible judgments")
        bounds=readcsv(p/"fine_tie_bounds.csv")
        proofs={(q["rule"],q["a"],q["b"],q["endpoint"]):q for q in obj["proofs"]}
        check(len(proofs)==len(obj["proofs"])==16 and len(bounds)==8,"proof count")
        panels={(q["model"],q["select"]):q for q in readcsv(p/"hierarchy.csv")}
        sensitivity={(q["a"],q["b"],q["block"]):q for q in readcsv(p/"fine_tie_samples.csv")}
        done=set()
        for row in bounds:
            r,a,b=row["rule"],row["a"],row["b"]
            check(r in ("any","same_parent"),r)
            label=(r,a,b)
            check(label not in done,label)
            done.add(label)
            check(int(row["patterns"])==(3**33 if r=="any" else (2**18)*(3**13)),label)
            check(float(row["min_delta"])-1e-10<=float(row["first_allowed"])<=float(row["max_delta"])+1e-10,label)
            if r=="any":eq(row["first_allowed"],row["default_first_column"],label)
            for group,field,n in [("all","f1_9",308),("majority","f1_9_no_tie",275)]:
                ref=sensitivity[a,b,group]
                check(int(ref["n"])==n,group)
                eq(ref["macro_a"],panels[a,"fine"][field],a)
                eq(ref["macro_b"],panels[b,"fine"][field],b)
                eq(ref["macro_delta"],float(ref["macro_a"])-float(ref["macro_b"]),label)
            eq(row["default_first_column"],sensitivity[a,b,"all"]["macro_delta"],label)
            for side,k in [("lower","min_delta"),("upper","max_delta")]:
                proof=proofs[r,a,b,side]
                eq(float(Fraction(proof["exact_value"])),row[k],label)
                eq(proof["delta"],row[k],label)
                check(proof["pruned"]+proof["exact_assignments"]==proof["total_supports"]>0,label)
        per_seed=readcsv(p/"fine_tie_seeds.csv")
        check(len(per_seed)==6,"individual seed sensitivity")
        for r in bounds:
            if (r["a"],r["b"])!=("repeat","chunk"):continue
            parts=[t for t in per_seed if t["rule"]==r["rule"]]
            check(sorted(int(t["seed"]) for t in parts)==[13,42,87],"repeat seeds")
            for key in ("first_allowed","default_first_column"):
                eq(r[key],statistics.mean(float(t[key]) for t in parts),key)
            lower=statistics.mean(float(t["min_delta"]) for t in parts)
            upper=statistics.mean(float(t["max_delta"]) for t in parts)
            check(lower<=float(r["min_delta"])+1e-10 and upper>=float(r["max_delta"])-1e-10,"shared adjudication")
        print("Tie analysis: 16 paired endpoints match the integer certificates and 8 resampling panels.")
    if (p/"oof_slices.csv").is_file():
        rows=readcsv(p/"oof_slices.csv")
        index={(s["name"],s["kind"],s["block"]):s for s in rows}
        check(len(index)==len(rows)==33,"slice inventory")
        for (model,kind,key),r in index.items():
            pooled=index[model,"all","all"]
            base=index["lr_qa_direct",kind,key]
            cm=[[int(r[f"cm{i}{j}"]) for j in range(3)] for i in range(3)]
            supports=[sum(v) for v in cm]
            check(min(map(min,cm))>=0 and sum(supports)>0,key)
            stats={"macro_f1":statistics.mean(divide(2*cm[i][i],supports[i]+sum(v[i] for v in cm)) for i in range(3)),
                   "accuracy":sum(cm[i][i] for i in range(3))/sum(supports)}
            check(supports==[int(r[f"n_{j}"]) for j in range(3)],key)
            check(sum(supports)==int(r["n"]),key)
            for field,value in [("macro_a",stats["macro_f1"]),("acc_a",stats["accuracy"]),
                                ("macro_b",base["macro_a"]),("macro_delta",stats["macro_f1"]-float(base["macro_a"]))]:
                eq(r[field],value,(model,kind,key,field))
            if all(supports):
                y=[int(pooled[f"n_{j}"]) for j in range(3)]
                temp=[[cm[i][j]*y[i]/supports[i] for j in range(3)] for i in range(3)]
                normalized=[2*temp[i][i]/(y[i]+sum(v[i] for v in temp)) for i in range(3)]
                eq(statistics.mean(normalized),r["standardized_f1"],(model,kind,key))
            else:check(not r["standardized_f1"],"no mass for an unsupported class")
            if kind=="all":
                check(int(r["n"])==3448,model)
                for i in range(3):
                    for j in range(3):
                        count=sum(int(index[model,"speaker",str(s)][f"cm{i}{j}"]) for s in range(4))
                        check(cm[i][j]==count,(model,i,j))
        print("Subgroups: 33 confusion matrices, paired differences and standardized scores agree.")
    if (p/"fine_windows.csv").is_file():
        blocks={(s["model"],s["block"]):s for s in readcsv(p/"fine_windows.csv")}
        diffs=readcsv(p/"fine_windows_diffs.csv")
        check(len(blocks)==24 and len(diffs)==6,"fine window inventory")
        for r in diffs:
            d=r["block"]
            a,b=blocks[r["a"],d],blocks[r["b"],d]
            check(int(r["n"])=={"all":3448,"multi":989,"single":2459}[d],d)
            for k,field in [("macro","macro_f1"),("acc","accuracy")]+[(f"f1_{i}",f"f1_{i}") for i in range(9)]:
                eq(r[k+"_delta"],float(a[field])-float(b[field]),(d,field))
            eq(int(r["corrected"])-int(r["lost"]),float(r["acc_delta"])*int(r["n"]),d)
        print("Fine strategy windows: 24 evaluations and 6 paired comparisons agree.")

def verify(path,preview=False):
    path=Path(path).resolve()
    manifest=readj(path/"manifest.json")
    check(manifest["schema"]==1,"schema")
    if not preview:check(manifest["status"]=="complete","release incomplete")
    required={str(t.relative_to(path).as_posix()) for t in path.rglob("*") if t.is_file()
              and t.name!=".DS_Store" and t!=path/"manifest.json"}
    check(set(manifest["files"])==required,("unexpected or missing files",set(manifest["files"])^required))
    for key,digest in manifest["files"].items():
        target=(path/key).resolve()
        check(path in target.parents and target.is_file(),key)
        check(hashlib.sha256(target.read_bytes()).hexdigest()==digest,key)
    print(f"SHA-256 verified for {len(required)} result files.")
    for task,n in (("qe",308),("wgm",1720)):
        evaluate(path,task,n)
    seven(path,preview)
    regional(path,preview)
    shift_account(path,preview)
    extra_transfer(path,preview)
    fold_extensions(path,preview)
    original(path,preview)
    allocation(path,preview)
    shuffled(path,preview)
    lexical(path)
    resource_use(path,preview)
    extra_checks(path,preview)
    if not preview:
        for name in ("checks/seven.json","checks/fine_tie_certificate.json","tables/oof_slices.csv",
                     "tables/compute_runs.csv","tables/fine_windows.csv","tables/tight.csv","tables/target_shift.csv"):
            check((path/name).is_file(),f"Missing analysis: {name}")
        stats=readj(path/"checks/audit.json")
        check(stats["remaining"]==[],"missing training jobs")
        winner=readj(path/"tables/choice_main.json")["winner"]
        eq(stats["train_runs"],107+6*len({"single","dual",winner}),"core training census")
        for family in ("main",):
            c=readj(path/f"tables/choice_{family}.json")
            for config in c["candidates"]:
                v=[x["f1"] for x in config["runs"]]
                eq(statistics.mean(v),config["val_mean"],"validation mean")
                eq(statistics.pstdev(v),config["val_sd"],"validation SD")
            best=max(c["candidates"],key=lambda a:a["val_mean"])
            eq(best["val_mean"],c["val_mean"],family)
            check((best["mode"],best["key"])==(c["winner"],c["key"]),family+" winner")
            check(max(best["runs"],key=lambda r:r["f1"])["seed"]==c["representative"],family+" example")
            print(f"{family}: {c['winner']}/{c['key']}, validation {c['val_mean']:.4f}, representative seed {c['representative']}")
    print("PASS. This snapshot deliberately omits individual gold labels. See README for the independent full check.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",nargs="?",type=Path,default=Path(__file__).resolve().parent/"report")
    p.add_argument("--preview",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    verify(args.path,args.preview)
