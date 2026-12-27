"""Compare two runs of the seven-fold lexical controls without their original inputs.

Use only the CSVs that predate the neural experiments. The optional comparison is
independent of model choice. Output contains counts and probability differences.
"""
from pathlib import Path
import argparse
import csv
import json
import math

LABELS=("Clear Reply","Ambivalent","Clear Non-Reply")
KEYS=["uid","gold_clarity","pred_clarity",*["p_"+k for k in LABELS]]

def data(path):
    rows=[]
    with path.open(newline="",encoding="utf-8") as f:
        q=csv.DictReader(f)
        assert q.fieldnames==KEYS
        for r in q:
            v=[float(r[k]) for k in KEYS[3:]]
            assert all(0<=x<=1 for x in v) and math.isclose(sum(v),1.,abs_tol=1e-8)
            assert LABELS[v.index(max(v))]==r["pred_clarity"]
            assert r["gold_clarity"] in LABELS
            rows.append((r["uid"],r["gold_clarity"],r["pred_clarity"],v))
    assert 470<=len(rows)<=515
    return rows

def compare(left,right):
    for ref in ("row/design.csv","group/design.csv","fold_sizes.csv"):
        assert (left/ref).read_bytes()==(right/ref).read_bytes(), ref
    records=[]
    for arm in ("row","group"):
        for inp in ("qa","question","answer"):
            seen=set()
            for i in range(1,8):
                sub=f"{arm}/fold{i}/lr_{inp}.csv"
                a,b=[data(q/sub) for q in (left,right)]
                assert len(a)==len(b)
                diff=0
                gap=0.
                for r,s in zip(a,b):
                    assert r[:2]==s[:2] and r[0] not in seen
                    seen.add(r[0])
                    diff+=int(r[2]!=s[2])
                    gap=max(gap,max(abs(u-v) for u,v in zip(r[3],s[3])))
                records.append(dict(split=arm,view=inp,fold=i,n=len(a),changed=diff,max_gap=gap))
            assert len(seen)==3448
    return dict(files=len(records),predictions=sum(r["n"] for r in records),
                different_predictions=sum(r["changed"] for r in records),
                max_probability_gap=max(r["max_gap"] for r in records),folds=records)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("left",type=Path,help="First results/seven directory")
    cli.add_argument("right",type=Path,help="Second results/seven directory")
    cli.add_argument("--output",type=Path,help="Write fold counts and differences")
    args=cli.parse_args()
    if not __debug__:raise RuntimeError("Use Python without -O to enable all checks.")
    result=compare(args.left,args.right)
    if args.output:
        with args.output.open("x",encoding="utf8") as f:json.dump(result,f,indent=2)
    print({k:v for k,v in result.items() if k!="folds"})
