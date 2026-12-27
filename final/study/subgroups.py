"""Descriptive slices on interview-held-out predictions, never a training feature."""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
from src.common import RESULTS,CLARITY
from .audit import read,numeric,probs
from .stats import compare,counted

# The four word lists are independent, approximate topic indicators on the
# TARGET QUESTION only. These are not adjudicated labels for whole interviews.
CUES={
    "economy":"""economy economies economic economics jobs unemployment wages recession
        tax taxes taxation budget deficit deficits debt trade tariff tariffs inflation
        prices spending financial banking markets stimulus""",
    "health":"""health healthcare medicare medicaid virus coronavirus covid pandemic
        vaccines vaccine vaccinated vaccination vaccinations masks mask hospitals hospital
        testing infections infection cdc obamacare""",
    "conflict":"""war wars military troops troop soldiers soldier army navy missile missiles
        nuclear weapons weapon bombing bombings combat ceasefire invasion terrorism terrorist
        terrorists taliban nato iraq iraqi afghanistan afghan syria syrian ukraine ukrainian""",
    "election":"""election elections electoral elect elected reelection vote voted voting voters
        ballot ballots polls polling campaign campaigns nominee nomination candidate candidates
        primary primaries caucus""",
}
SETS={key:frozenset(words.split()) for key,words in CUES.items()}
def tags(question):
    tokens=set(re.findall(r"[a-z]+",question.casefold()))
    return {name:int(not words.isdisjoint(tokens)) for name,words in SETS.items()}

def save_flags(root,samples):
    m=read(root/"checks/qe_pool_metadata.csv")
    assert samples.uid.equals(m.uid) and samples.label.equals(m.gold)
    assert len(samples)==3448 and samples.text_a.str.split().str.len().equals(m.q_words)
    out=pd.DataFrame([tags(q) for q in samples.text_a])
    out.insert(0,"uid",samples.uid.to_numpy())
    out.to_csv(root/"checks/qe_pool_cues.csv",index=False)
    print("Question cues",out[list(SETS)].sum().to_dict(),out[list(SETS)].sum(axis=1).value_counts().to_dict())

def standard(cm,totals):
    """Reweight each actual class to its pooled prevalence. No extrapolation when unsupported."""
    own=cm.sum(1)
    if not np.all(own>0):return np.nan
    shifted=(cm/own[:,None])*totals[:,None]
    np.testing.assert_allclose(shifted.sum(1),totals,atol=1e-8)
    return counted(shifted)["F1"].mean()

def run(root,models=("first_direct","single_direct","lr_qa_direct")):
    d=read(root/"checks/qe_pool_metadata.csv")
    cues=read(root/"checks/qe_pool_cues.csv")
    assert cues.uid.equals(d.uid) and list(cues)==["uid",*SETS]
    flags=cues[list(SETS)].to_numpy()
    assert set(np.unique(flags))=={0,1}
    y=numeric(d.gold,CLARITY)
    totals=np.bincount(y,minlength=3)
    assert sorted(d.speaker.unique())==[0,1,2,3]
    preds={}
    for name in models:
        z=read(root/f"ensembles/oof/{name}.csv")
        assert z.uid.equals(d.uid) and z.gold.equals(d.gold) and z.fold.equals(d.fold)
        preds[name]=numeric(z.pred,CLARITY)
        assert np.array_equal(preds[name],probs(z,CLARITY).argmax(1))
    union=flags.sum(1)
    group=[("all","all",np.ones(len(y),dtype=bool))]
    group.extend(("speaker",str(i),d.speaker.to_numpy()==i) for i in range(4))
    group.extend(("cue",key,cues[key].to_numpy()==1) for key in SETS)
    group += [("cue","none",union==0),("cue","multiple",union>=2)]
    rows=[]
    for kind,key,mask in group:
        target=y[mask]
        support=np.bincount(target,minlength=3)
        for name,pr in preds.items():
            cm=np.bincount(target*3+pr[mask],minlength=9).reshape(3,3)
            assert np.array_equal(cm.sum(1),support)
            metrics=counted(cm)
            r=compare(target,pr[mask],preds[models[-1]][mask],d.interview.to_numpy()[mask],3)
            assert abs(metrics["F1"].mean()-r["macro_a"])<1e-10
            rows.append(dict(name=name,kind=kind,block=key,**{f"n_{k}":n for k,n in enumerate(support)},
                             **{f"cm{i}{j}":cm[i,j] for i in range(3) for j in range(3)},
                             standardized_f1=standard(cm,totals),reference=models[-1],**r))
    t=pd.DataFrame(rows)
    for name in models:
        zz=t[t.name==name]
        area=zz[zz.kind=="speaker"]
        assert len(area)==4 and area.n.sum()==len(y)
        for col in [f"cm{i}{j}" for i in range(3) for j in range(3)]:
            assert area[col].sum()==zz.iloc[0][col]
        assert np.isclose(zz.iloc[0].macro_a,zz.iloc[0].standardized_f1)
    t.to_csv(root/"tables/oof_slices.csv",index=False)
    print("Subgroups",len(t),"comparisons including self-checks")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","evaluate"))
    r=Path(RESULTS)
    if p.parse_args().stage=="prepare":
        from src.data import load_split
        save_flags(r,load_split("qe_pool"))
    else:
        run(r)
