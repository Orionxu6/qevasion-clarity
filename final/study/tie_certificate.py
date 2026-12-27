"""An independent exact-integer verifier of shared tie-break sensitivity.

Uses an LP price heuristic to order/prune support vectors, then exact integer
upper bounds and exact bipartite matchings. No trust in LP/MIP optimality.
Read only text-free public-task metadata, aggregated tables and predictions.
"""
from pathlib import Path
import math, json, collections, time
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from sklearn.metrics import f1_score

# Independent task inventory; the parent map is learned from the 3,448 unambiguous categories.
LABS=['Explicit','Implicit','Dodging','General','Deflection','Partial/half-answer','Declining to answer','Claims ignorance','Clarification']
names=['dual','fine','hier','chunk','first','repeat']
pairs=[('dual','fine'),('hier','fine'),('chunk','first'),('repeat','chunk')]
def check(a,b,tol=2e-13):
    assert abs(a-b)<tol,(a,b)
def labels(s):
    return np.array([LABS.index(z) for z in s])
def score(y,p,k):
    y=list(map(int,y));n=len(p)
    def one(v):
        q=list(map(int,v)); exact=Fraction()
        for c in range(k):
            denom=y.count(c)+q.count(c)
            if denom:
                exact+=Fraction(2*sum(x==z==c for x,z in zip(y,q)),denom)
        return exact/k
    return sum(one(v) for v in p)/n
def inventory(R):
    def read(path):
        return pd.read_csv(R/path,float_precision="round_trip",low_memory=False)
    witness=json.loads((R/'checks/fine_tie_witnesses.json').read_text())
    assert witness['classes']==LABS
    m=read('checks/qe_test_metadata.csv')
    v=read('checks/qe_val_metadata.csv')
    train=read('checks/qe_pool_metadata.csv')
    assert train.groupby('fine').gold.nunique().eq(1).all()
    parent=train.groupby('fine').gold.first().to_dict()
    assert set(parent)==set(LABS)
    votes=m[['vote1','vote2','vote3']].to_numpy()
    ref=[]; tied=[]; tally=collections.Counter()
    for i,row in enumerate(votes):
        cnt=collections.Counter(row)
        best=max(cnt.values());tally[best]+=1
        val=next(z for z in row if cnt[z]==best)
        ref.append(LABS.index(val))
        if best==1:tied.append(i)
        else:assert parent[val]==m.gold[i]
    ref=np.array(ref)
    assert tally=={1:33,2:150,3:125}
    assert np.array_equal(ref,labels(m.fine)) and tied==witness['tie_indices']
    allowed={'any':[[LABS.index(s) for s in votes[i]] for i in tied],
             'same_parent':[[LABS.index(s) for s in votes[i] if parent[s]==m.gold[i]] for i in tied]}
    assert all(allowed['same_parent'])
    violations=sum(parent[LABS[ref[i]]]!=m.gold[i] for i in range(len(m)))
    audit={'vote_support':dict(tally),'ties':len(tied),'first_column_parent_mismatches':violations,
           'labels':{k:dict(collections.Counter(map(len,x))) for k,x in allowed.items()},
           'selections':{},'prediction_ties':{}}
    pred={}
    for model in names:
        answers=[];chosens=[];n_tie=[]
        for seed in (13,42,87):
            tag=f'study/{model}_s{seed}'
            rec=json.loads((R/tag/'progress.json').read_text())
            run=json.loads((R/tag/'run.json').read_text())
            assert run['chosen']==rec['chosen'] and run['history']==rec['history']
            scores=[]
            for epoch in range(1,6):
                d=read(f'{tag}/ep{epoch}_val.csv')
                assert d.uid.equals(v.uid) and d.gold_evasion.equals(v.fine)
                out=d[['p_evasion_'+lab for lab in LABS]].to_numpy().argmax(1)
                s=f1_score(labels(v.fine),out,labels=list(range(9)),average='macro',zero_division=0)
                check(s,rec['history'][epoch-1]['val']['fine'])
                scores.append(s)
            choose=int(np.argmax(scores))+1
            assert choose==rec['chosen']['fine']
            chosens.append(choose)
            t=read(f'{tag}/ep{choose}_test.csv')
            assert t.uid.equals(m.uid) and t.gold_evasion.equals(m.fine)
            mat=t[['p_evasion_'+lab for lab in LABS]].to_numpy()
            assert np.isfinite(mat).all() and np.allclose(mat.sum(1),1,atol=1e-6)
            z=mat.argmax(1)
            assert np.array_equal(z,labels(t.pred_evasion))
            n_tie.append(int(((mat==mat.max(1,keepdims=True)).sum(1)>1).sum()))
            answers.append(z)
        audit['selections'][model]=chosens
        audit['prediction_ties'][model]=n_tie
        pred[model]=np.stack(answers)
    print('SELECTIONS',audit,flush=True)
    real=read('tables/fine_tie_bounds.csv')
    results=[]
    assert len(witness['endpoints'])==len(real)==8
    for case in witness['endpoints']:
        rule,a,b=[case[k] for k in ['rule','a','b']]
        assert (a,b) in pairs
        report=real[(real.rule==rule)&(real.a==a)&(real.b==b)].iloc[0]
        opts=allowed[rule]
        assert math.prod(map(len,opts))==int(report.patterns)
        assert sum(len(x)>1 for x in opts)==int(report.decisions)
        def delta(z):
            return score(z,pred[a],9)-score(z,pred[b],9)
        check(float(delta(ref)),report.default_first_column)
        first=ref.copy();first[tied]=[x[0] for x in opts]
        check(float(delta(first)),report.first_allowed)
        for k,col,sign in [('lower','min_delta',-1),('upper','max_delta',1)]:
            obj=case[k]
            assert len(obj['assignment'])==len(tied)
            assert all(q in opt for q,opt in zip(obj['assignment'],opts))
            chosen=ref.copy();chosen[tied]=obj['assignment']
            if rule=='same_parent':
                assert all(parent[LABS[i]]==v for i,v in zip(chosen,m.gold))
            val=delta(chosen)
            check(float(val),report[col])
            check(float(val),obj['change']);check(float(val),obj['dual_bound'])
            # Verify the paired difference by sklearn on the same vector for all six predictions.
            check(np.mean([f1_score(chosen,p,average='macro',labels=list(range(9)),zero_division=0)-f1_score(chosen,q,average='macro',labels=list(range(9)),zero_division=0) for p,q in zip(pred[a],pred[b])]),float(val))
            results.append((rule,a,b,k,sign,val))
    audit['feasible_endpoints']=len(results)
    return audit,ref,tied,allowed,pred,results

def prepare(y,a,b,ids,allowed,classes):
    """Scale every F1 contribution by a multiple of each possible denominator."""
    n=len(y)
    v=len(a)
    unit=math.lcm(*range(1,2*n+1))
    scale=unit*classes*v
    locked=np.ones(n,bool);locked[ids]=False
    costs=[]
    for c in range(classes):
        opts=[i for i,o in enumerate(allowed) if c in o]
        known=(y==c)&locked
        L=sum(len(allowed[i])==1 for i in opts)
        levels={}
        for k in range(L,len(opts)+1):
            base=0; bonus={i:0 for i in opts}
            for model,sign in ((a,1),(b,-1)):
                for p in model:
                    denom=int(sum(known)+k+(p==c).sum())
                    if not denom:continue
                    val=2*sign*(unit//denom)
                    base+=val*int((p[known]==c).sum())
                    for i in opts:
                        if p[ids[i]]==c:bonus[i]+=val
            levels[k]=(base,bonus)
        costs.append(levels)
    return scale,costs

def price_hint(costs,n,scale):
    """Find *heuristic* per-row prices. No LP bound is trusted in the proof.
    For each class and candidate support k, the top k net benefits are bounded
    using k times a threshold plus the sum of positive excesses over it.
    """
    nclass=len(costs)
    objective=[1.]*(n+nclass); bounds=[(None,None)]*len(objective)
    rows=[]; cols=[]; entries=[]; limits=[]
    def new(free=False):
        j=len(objective);objective.append(0.)
        bounds.append((None,None) if free else (0,None))
        return j
    def constraint(terms,rhs):
        rows.extend([len(limits)]*len(terms))
        cols.extend(i for i,a in terms);entries.extend(a for i,a in terms)
        limits.append((rhs/scale)*1e6)
    for c,table in enumerate(costs):
        for k,(base,edge) in table.items():
            if k==0:
                constraint([(n+c,-1)],-base)
            elif k==len(edge):
                constraint([(n+c,-1)]+[(i,-1) for i in edge],-base-sum(edge.values()))
            else:
                cut=new(True);pos=[]
                for i,w in edge.items():
                    j=new();pos.append(j)
                    constraint([(i,-1),(cut,-1),(j,-1)],-w)
                constraint([(n+c,-1),(cut,k)]+[(j,1) for j in pos],-base)
    mat=coo_matrix((entries,(rows,cols)),shape=(len(limits),len(objective))).tocsr()
    res=linprog(objective,A_ub=mat,b_ub=limits,bounds=bounds,method='highs-ds')
    if not res.success:return [0]*n
    return [round(Fraction(float(v))*scale/1000000) for v in res.x[:n]]

def solve_matching(weights,classes,magnitude):
    """Exact shortest augmenting paths with integer dual labels for a square assignment.
    Rows are disputed items, columns are k duplicates of each class. No MIP solver.
    """
    n=len(classes)
    matrix=[None]+[[0]+[-weights[c].get(i,-magnitude) for c in classes] for i in range(n)]
    us=[0]*(n+1);vs=[0]*(n+1);matched=[0]*(n+1);previous=[0]*(n+1)
    for i in range(1,n+1):
        matched[0]=i; j0=0
        inf=magnitude*100*n
        distance=[inf]*(n+1)
        used=[False]*(n+1)
        while True:
            used[j0]=True
            row=matched[j0];cache=matrix[row];offset=us[row]
            step=inf;nextj=0
            for j in range(1,n+1):
                if used[j]:continue
                link=cache[j]-offset-vs[j]
                if link<distance[j]:
                    distance[j]=link;previous[j]=j0
                if distance[j]<step:
                    step=distance[j];nextj=j
            assert nextj
            for j in range(n+1):
                if used[j]:
                    us[matched[j]]+=step;vs[j]-=step
                else:distance[j]-=step
            j0=nextj
            if matched[j0]==0:break
        while j0:
            j1=previous[j0];matched[j0]=matched[j1];j0=j1
    assert sorted(matched[1:])==list(range(1,n+1))
    # A matching and feasible dual potentials of equal value give an integer certificate.
    dual=sum(us[1:])+sum(vs[1:])
    primal=sum(matrix[matched[j]][j] for j in range(1,n+1))
    assert primal==dual
    assert all(us[i]+vs[j]<=matrix[i][j] for i in range(1,n+1) for j in range(1,n+1))
    if any(matched[j]-1 not in weights[classes[j-1]] for j in range(1,n+1)):return None
    return -primal

def prove(scale,costs,n,target,use_prices=True):
    """Check all support vectors by exact branch and bound, using integer-only decisions."""
    assert (target*scale).denominator==1
    goal=int(target*scale)
    prices=price_hint(costs,n,scale) if use_prices else [0]*n
    total_price=sum(prices)
    U=[{k:fixed+sum(sorted((value-prices[i] for i,value in row.items()),reverse=True)[:k])
             for k,(fixed,row) in table.items()} for table in costs]
    suffix=[{} for j in range(len(U)+1)]
    ways=[{} for j in range(len(U)+1)]
    suffix[-1]={0:0};ways[-1]={0:1}
    for j in range(len(U)-1,-1,-1):
        for k,x in U[j].items():
            for r,v in suffix[j+1].items():
                if r+k>n:continue
                if k+r not in suffix[j] or suffix[j][k+r]<x+v:suffix[j][k+r]=x+v
                ways[j][k+r]=ways[j].get(k+r,0)+ways[j+1][r]
    visited=pruned=infeasible=checked=0
    best=None
    def search(c,remaining,accum,choice):
        nonlocal visited,pruned,infeasible,checked,best
        if remaining not in suffix[c]:return
        visited+=1
        if accum+suffix[c][remaining]<=goal:
            pruned+=ways[c][remaining];return
        if c==len(U):
            assert remaining==0
            picked=[table[k] for k,table in zip(choice,costs)]
            fixed=sum(t[0] for t in picked)
            edges=[t[1] for t in picked]
            slots=[i for i,count in enumerate(choice) for _ in range(count)]
            optimum=solve_matching(edges,slots,scale*max(n,1)*16)
            checked+=1
            if optimum is None:infeasible+=1;return
            result=fixed+optimum
            if best is None or result>best:best=result
            assert result<=goal,(choice,float(result/scale),float(target))
            return
        for k,cost in U[c].items():
            if k<=remaining:search(c+1,remaining-k,accum+cost,choice+[k])
    search(0,n,total_price,[])
    assert pruned+checked==ways[0][n]
    return dict(total_supports=ways[0][n],pruned=pruned,exact_assignments=checked,infeasible=infeasible,
                search_nodes=visited,before_matching_gap=float((total_price+suffix[0][n]-goal)/scale))

def allproofs(inventory_result):
    audit,ref,ids,allowed,pred,results=inventory_result
    proofs=[]
    for rule,a,b,endpoint,sign,value in results:
        begin=time.time()
        u,v=(a,b) if sign>0 else (b,a)
        scale,cost=prepare(ref,pred[u],pred[v],ids,allowed[rule],9)
        data=prove(scale,cost,len(ids),value*sign)
        print(rule,a,b,endpoint,round(float(value),8),data,round(time.time()-begin,3),flush=True)
        proofs.append(dict(rule=rule,a=a,b=b,endpoint=endpoint,exact_value=str(value),delta=float(value),**data))
    audit['proofs']=proofs
    return audit

def run(root):
    result=allproofs(inventory(root))
    assert len(result['proofs'])==16
    assert len(set((r['rule'],r['a'],r['b'],r['endpoint']) for r in result['proofs']))==16
    (root/'checks/fine_tie_certificate.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=="__main__":
    from src.common import RESULTS
    if not __debug__:raise RuntimeError("This verifier needs assertions; run without -O.")
    run(Path(RESULTS))

