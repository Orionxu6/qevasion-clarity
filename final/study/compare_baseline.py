"""Compare two completed prepare.sh runs in independent project/venv directories.
Compare on pairs of actual files. No text, sample identifiers or absolute directories are emitted.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as r:
        for chunk in iter(lambda:r.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def check(root,again):
    root,again=root.resolve(),again.resolve()
    info={"kind":"independent preprocessing, QEvasion and WildGuardMix baselines",
          "different_venv":not (root/".venv/pyvenv.cfg").samefile(again/".venv/pyvenv.cfg"),
          "prepared_at":[(p/"results/env/environment.txt").read_text().splitlines()[0] for p in [root,again]]}
    if root==again or not info["different_venv"]: raise ValueError("Use two separate work directories and venvs")
    info["dependency_freezes_equal"]=(digest(root/"results/env/requirements-lock.txt")==digest(again/"results/env/requirements-lock.txt"))
    expected={s.split()[1]:s.split()[0] for s in (root/"configs/expected-splits.sha256").read_text().splitlines() if s}
    if len(expected)!=8:raise ValueError("Expected eight splits")
    for key in ("01_data","02_fields","03_eda","04_tfidf","05_transfer_tfidf","06_splits"):
        for path in [root,again]:
            if not (path/f"results/logs/{key}.done").exists():raise ValueError("Missing status for "+key)
    def predictions(p):
        return set(str(k.relative_to(p)) for pattern in ("results/qevasion/*/predictions_*.csv",
                    "results/transfer/*predictions_*.csv") for k in p.glob(pattern))
    pred=predictions(root)
    if len(pred)!=14 or pred!=predictions(again):raise ValueError("Expected identical 14 baseline prediction sets")
    details=[]
    for name in sorted(set(expected)|pred):
        first,second=root/name,again/name
        sha=digest(first)
        if first.samefile(second):raise ValueError("Shared output for "+name)
        if name in expected and sha!=expected[name]:raise ValueError("Unexpected split for "+name)
        record={"file":name,"kind":"predictions" if name in pred else "split",
                "original_sha256":sha,"repeat_sha256":digest(second)}
        if name in pred:
            with first.open(encoding="utf8",newline="") as f:
                reader=csv.DictReader(f)
                if not {"uid","gold","pred"}<=set(reader.fieldnames):raise ValueError(name)
                uids=[r["uid"] for r in reader]
                if len(uids)!=len(set(uids)) or not uids:raise ValueError(name)
                record["rows"]=len(uids)
        details.append(record)
    info.update(files=details,matched=sum(r["original_sha256"]==r["repeat_sha256"] for r in details),
                prediction_records=sum(r.get("rows",0) for r in details))
    return info

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("replication",type=Path)
    ns=parser.parse_args()
    findings=check(ns.reference,ns.replication)
    print(json.dumps(findings,indent=2))
    if findings["matched"]!=22:raise SystemExit("Some outputs differ; inspect the hashes above")

