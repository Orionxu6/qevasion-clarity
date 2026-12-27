"""Audit exact versus normalized target text in the reporter block without retaining text."""
import pandas as pd
from pathlib import Path
from src.common import RESULTS,save_json
from src.data import load_split
from .splits import key

def check():
    root=Path(RESULTS)
    m=pd.read_csv(root/"origin/test.csv")
    d=load_split("qevasion_test")
    assert len(m)==len(d)==308 and m.uid.equals(d.uid)
    raw=[q in t for q,t in zip(d.text_a,d.interview_question)]
    normalized=[key(q) in key(t) for q,t in zip(d.text_a,d.interview_question)]
    assert normalized==m.substring.tolist()
    out={}
    for name,use in (("all",m.uid.notna()),("absent",m.absent),("partial",m.partial),("visible",~m.cut)):
        out[name]={"n":int(use.sum()),"exact":int((use & pd.Series(raw)).sum()),
                   "normalized":int((use & pd.Series(normalized)).sum())}
    assert out["absent"]=={"n":126,"exact":37,"normalized":54}
    save_json(out,root/"checks/field_match.json")
    print("Verified unconditional token cutoff and substring conventions",out)
if __name__=="__main__":check()

