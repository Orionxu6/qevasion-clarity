"""Exact test-set oracle bounds for a deterministic function of identical inputs.

Analysis only. Do not train with, select with, or export per-example oracle labels.
The objective is the highest attainable macro F1 on these fixed labelled rows,
not an estimate of future performance.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
from fractions import Fraction
from pathlib import Path
import random
import pandas as pd
import numpy as np
from src.common import CLARITY,RESULTS,save_json
from .audit import read,numeric

def frontier(values):
    # Retain only Pareto maxima of (TP0,TP1,TP2). Predicted totals are already the same.
    if len(values)<=1:return values
    best={}
    out=set()
    for a,b,c in sorted(values,reverse=True):
        if any(v>=b and w>=c for v,w in best.items()):continue
        out.add((a,b,c))
        best[b]=max(best.get(b,-1),c)
    return out

def exact(groups):
    # A pure group can always be classified correctly at an optimum: that increases
    # its own F1 and cannot hurt the former class, which only loses false positives.
    actual=tuple(sum(row[i] for row in groups) for i in range(3))
    assert min(actual)>0
    base=tuple(sum(row[i] for row in groups if max(row)==sum(row)) for i in range(3))
    ambiguous=sorted((r for r in groups if max(r)<sum(r)),key=lambda r:(sum(r),r))
    states={(base[0],base[1]):{base}}
    for row in ambiguous:
        n=sum(row)
        tmp=defaultdict(set)
        for (p,q),possible in states.items():
            for a,b,c in possible:
                tmp[p+n,q].add((a+row[0],b,c))
                tmp[p,q+n].add((a,b+row[1],c))
                tmp[p,q].add((a,b,c+row[2]))
        states={k:frontier(s) for k,s in tmp.items()}
    total=sum(actual)
    best=Fraction(0)
    best_accuracy=0
    for (p,q),possible in states.items():
        den=[actual[0]+p,actual[1]+q,actual[2]+total-p-q]
        for tp in possible:
            f=sum(Fraction(2*h,v) for h,v in zip(tp,den))/3
            best=max(best,f)
            best_accuracy=max(best_accuracy,sum(tp))
    assert best_accuracy==sum(max(v) for v in groups)
    return best,best_accuracy

def check():
    rng=random.Random(20261227)
    for _ in range(12):
        gs=[(1,0,0),(0,1,0),(0,0,1)]
        for j in range(rng.randint(2,5)):
            a=rng.choice([(0,1,2),(1,1,1),(2,0,1),(1,2,0),(1,3,1)])
            gs.append(a)
        y=tuple(sum(v[i] for v in gs) for i in range(3))
        best=Fraction(0)
        for choice in product(range(3),repeat=len(gs)):
            p=[sum(sum(v) for k,v in zip(choice,gs) if k==i) for i in range(3)]
            a=[sum(v[i] for k,v in zip(choice,gs) if k==i) for i in range(3)]
            f=sum(Fraction(2*n,c+d) for n,c,d in zip(a,y,p))/3
            best=max(best,f)
        assert best==exact(gs)[0]

def run(root):
    root=Path(root)
    m=read(root/"checks/qe_test_metadata.csv")
    orig=read(root/"origin/test.csv")
    assert m.uid.equals(orig.uid)
    scores=[]
    counts=[]
    y=numeric(m.gold,CLARITY)
    for key,u in [("right",orig.right_input),("keep",orig.keep_input),("mask",orig.mask_input),
                  ("answer_text",m.answer),("question_text",m.question),("pair_text",m.pair)]:
        for block,select in [("all",np.ones(len(m),bool)),("long",orig.cut.values)]:
            hist=defaultdict(lambda:[0,0,0])
            for i,c in zip(u[select],y[select]):hist[i][c]+=1
            gs=[tuple(row) for row in hist.values()]
            best,n=exact(gs)
            support=len(m[select])
            mixed=[r for r in gs if max(r)<sum(r)]
            for row,number in sorted(Counter(gs).items()):
                counts.append(dict(input=key,block=block,c=row[0],a=row[1],n=row[2],groups=number))
            scores.append(dict(input=key,block=block,rows=support,distinct=len(gs),mixed=len(mixed),
                               mixed_rows=sum(map(sum,mixed)),min_wrong=support-n,acc_max=n/support,
                               f1_num=best.numerator,f1_den=best.denominator,macro_f1_max=float(best)))
    tab=root/"tables"
    tab.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(scores)
    df.to_csv(tab/"input_limits.csv",index=False)
    pd.DataFrame(counts).to_csv(tab/"input_histogram.csv",index=False)
    print(df[df.block=="all"].round(5).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    opt=p.parse_args()
    check()
    run(opt.root)
