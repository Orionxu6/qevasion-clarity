"""Same-answer supervised comparisons. The rank term is training-only."""
import hashlib
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def qa_ids(tok, df):
    q = tok(df.text_a.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    a = tok(df.text_b.tolist(),add_special_tokens=False,verbose=False)["input_ids"]
    return q,a

class CommonPrefix(Dataset):
    """Keep QA delimiters. At fixed answer, use the same number of visible answer tokens."""
    def __init__(self,df,tok,max_len=512):
        df = df.reset_index(drop=True)
        q,a = qa_ids(tok,df)
        sizes = df.assign(size=list(map(len,q))).groupby(["group","text_b"])["size"].transform("max")
        self.rows = []
        self.truncated = []
        for i,(u,v) in enumerate(zip(q,a)):
            keep = max_len - 4 - int(sizes.iloc[i])
            assert keep>0
            ids = [tok.cls_token_id]+u+[tok.sep_token_id]*2+v[:keep]+[tok.sep_token_id]
            self.truncated.append(len(v)>keep)
            self.rows.append({"input_ids":ids,"y_clarity":int(df["_y_clarity"].iloc[i])})
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        return self.rows[i]


def candidates(frame):
    df = frame.reset_index(drop=True)
    discord = df.groupby(["group","text_a","text_b"]).label.transform("nunique")>1
    edges = []
    for _, group in df.loc[~discord].groupby(["group","text_b"],sort=False):
        for i,j in combinations(group.index,2):
            if df.at[i,"text_a"]!=df.at[j,"text_a"] and df.at[i,"label"]!=df.at[j,"label"]:
                edges.append((int(i),int(j)))
    return edges

class PairBatches:
    """Uniformly shuffle the disjoint pairs and packed singleton pairs. No row repeated."""
    def __init__(self,df,ds,seed,batch):
        assert batch%2==0
        self.ds = ds
        self.batch = batch
        self.edges = candidates(df)
        self.seed = seed
        self.epoch = 0
        self.records = []

    def __len__(self):
        return (len(self.ds)+self.batch-1)//self.batch

    def schedule(self,epoch):
        rng = np.random.default_rng([self.seed,epoch,23])
        used = set()
        pieces = []
        for k in rng.permutation(len(self.edges)):
            a,b = self.edges[k]
            if a in used or b in used:
                continue
            if rng.random()<0.5:
                a,b = b,a
            pieces.append([(a,1),(b,0)])
            used.update([a,b])
        single = rng.permutation(sorted(set(range(len(self.ds)))-used)).tolist()
        pieces.extend([[(single[k],0),(single[k+1],0)] for k in range(0,len(single)-1,2)])
        out = [item for i in rng.permutation(len(pieces)) for item in pieces[i]]
        if len(single)%2:
            out.append((single[-1],0))
        assert sorted(i for i,_ in out)==list(range(len(self.ds)))
        assert all(k%2==0 for k,(_,m) in enumerate(out) if m)
        return out

    def __iter__(self):
        self.epoch += 1
        order = self.schedule(self.epoch)
        self.records.append(dict(epoch=self.epoch,n_pairs=sum(m for _,m in order),
                                 order_hash=hashlib.sha256(str(order).encode()).hexdigest()))
        for i in range(0,len(order),self.batch):
            yield [dict(self.ds[j],pair_start=m) for j,m in order[i:i+self.batch]]


def fractions(items,arm):
    """Distribute the K extra CE units over an effective batch, before microbatching."""
    assert arm in ("u","c") and items
    m=[0]*len(items)
    for i,v in enumerate(items):
        if v["pair_start"]:
            assert i%2==0 and i+1<len(m)
            assert items[i]["y_clarity"]!=items[i+1]["y_clarity"]
            m[i]=m[i+1]=1
    labs=[item["y_clarity"] for item in items]
    n=[labs.count(k) for k in range(3)]
    extra=[sum(v for z,v in zip(labs,m) if z==k) for k in range(3)]
    if arm=="u":
        weights=[sum(m)/len(items)]*len(items)
    else:
        weights=[extra[c]/n[c] for c in labs]
        for c in range(3):
            assert abs(sum(w for w,k in zip(weights,labs) if k==c)-extra[c])<1e-10
    assert abs(sum(weights)-sum(m))<1e-10
    assert all(0<=w<=1 for w in weights)
    for row,w in zip(items,weights):
        row["add_ce"]=w
    return m,n,extra,weights


def extra_loss(logits,y,items,arm):
    if arm in ("u","c"):
        coeff=logits.new_tensor([x["add_ce"] for x in items])
        return (F.cross_entropy(logits,y,reduction="none")*coeff).sum()
    idx = [i for i,m in enumerate(items) if m["pair_start"]]
    if not idx or arm=="p0":
        return logits.new_zeros(())
    assert max(idx)+1<len(items)
    ix = torch.tensor(idx,dtype=torch.long,device=logits.device)
    if arm=="p1":
        j = torch.cat([ix,ix+1])
        return F.cross_entropy(logits[j],y[j],reduction="sum")
    assert arm=="p2"
    d = logits[ix,y[ix]] + logits[ix+1,y[ix+1]] - logits[ix,y[ix+1]] - logits[ix+1,y[ix]]
    return 2*F.softplus(-d).sum()
