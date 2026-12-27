"""Audit near-duplicate pairs with exact Jaccard similarity of normalized 5-character sets.
Questions are indexed with complete postings, no subsampling or MinHash false negatives.
"""
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

from src.common import RESULTS, save_json, log
from src.data import load_split
from .splits import key
from .source_control import blocked

def grams(s):
    if len(s)<=5: return {s}
    return {s[i:i+5] for i in range(len(s)-4)}

def overlap(a,b):
    a,b=[d[["text_a","text_b"]].map(key).reset_index(drop=True) for d in (a,b)]
    buckets=defaultdict(list)
    for i,q in enumerate(b.text_a):
        buckets[q].append(i)
    queries=list(buckets)
    lengths=[]
    postings=defaultdict(list)
    for i,q in enumerate(queries):
        g=grams(q)
        lengths.append(len(g))
        for gram in g:
            postings[gram].append(i)
    qrows=set()
    both=set()
    n,qtotal=0,0
    best=0.
    other={}
    for q,group in a.groupby("text_a",sort=False):
        u=grams(q)
        cand=Counter(j for gram in u for j in postings.get(gram,()))
        for j,common in cand.items():
            sq=common/(len(u)+lengths[j]-common)
            if sq<.8:continue
            for i,v in zip(group.index,group.text_b):
                ga=grams(v)
                for k in buckets[queries[j]]:
                    qtotal+=1
                    qrows.add(k)
                    if k not in other: other[k]=grams(b.text_b.iloc[k])
                    gb=other[k]
                    shared=len(ga&gb)
                    sa=shared/(len(ga)+len(gb)-shared)
                    best=max(best,min(sq,sa))
                    if sa>=.8:
                        n+=1
                        both.add(k)
    return dict(rows_left=len(a),rows_right=len(b),near_Q_right=len(qrows),near_Q_pairs=qtotal,
                near_QA_right=len(both),near_QA_pairs=n,exact_Q_right=int(b.text_a.isin(set(a.text_a)).sum()),
                exact_A_right=int(b.text_b.isin(set(a.text_b)).sum()),max_joint_given_question_sim_08=best)
def run():
    root=Path(RESULTS)
    tr,va,te=[load_split("qevasion_"+s) for s in ("train","val","test")]
    hold,pool,clean=blocked(tr,va,te[["group","text_b"]])
    wg,wt=[load_split("wgm_"+s) for s in ("pool","test")]
    m=pd.read_csv(root/"checks/wgm_membership.csv")
    assert list(wg.uid)==list(m.uid)
    wf=wg[m.s42_p100=="fit"]
    wv=wg[m.s42_p100=="val"]
    out={}
    for k,a,b in [("qe_fit_val",tr,va),("qe_fit_test",tr,te),("qe_val_test",va,te),
                  ("clean_fit_val",clean,hold),("clean_fit_test",clean,te),("clean_val_test",hold,te),
                  ("wgm_fit_val",wf,wv),("wgm_pool_test",wg,wt)]:
        r=overlap(a,b)
        out[k]=r
        log(f"{k} similar Q rows {r['near_Q_right']}, similar QA {r['near_QA_right']}, exact answers {r['exact_A_right']}")
    save_json(out,root/"checks/near_overlap.json")
if __name__=="__main__":
    run()
