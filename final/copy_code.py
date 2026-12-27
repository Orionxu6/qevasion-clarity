"""Make a clean training copy without results, raw data, credentials, model files or completion markers."""
import argparse
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
DIRS={
    "src":"""__init__ adapter common data eda profile_fields roberta tfidf transfer_tfidf""",
    "study":"""__init__ alignment audit cases ceilings checkpoint choice combine costs diagnose
        compare_baseline engine field_match fold_external fold_linear frozen frozen_eval handoff leakage length_balance
        length_only lexical_check linear metadata origin origin_eval pair_eval paired plots position probe_results readout
        release results robustness seven_design seven_eval seven_train shift shuffle shuffle_eval source_control splits
        stats subgroups subspace summarize test_units tie_bounds tie_certificate transfer_results verify_derived window_eval windows"""
}
SCRIPTS="""env prepare run_all run_extensions run_folds run_frozen run_large_suite run_linear
    run_origin run_phase2 run_qe run_scale run_seven run_source run_transfer run_window_folds runtime setup"""
CONFIG="""default.json expected-splits.sha256 checkpoints/large.json checkpoints/mnli.json
          datasets/qevasion.json datasets/wildguardmix.json"""
NOTES="""final_scope scale_questions protocol extension matching oof_windows window_controls replication original
         frozen source_check readout_checks alignment shuffle reproduction subgroups tie_bounds subspace shift position"""
CORE="""requirements-lock.txt verify_report.py verify_local.py copy_code.py"""
OPTIONAL=(".gitignore","README.md","GUIDE.md","probes/manifest.json","probes/decisions.csv","probes/questions.csv")

def required():
    paths=[Path(p) for p in CORE.split()]
    for d,names in DIRS.items():
        paths += [Path(d,f"{n}.py") for n in names.split()]
    paths += [Path(f"{k}.sh") for k in SCRIPTS.split()]
    paths += [Path("configs",p) for p in CONFIG.split()]
    paths += [Path("notes",p+".md") for p in NOTES.split()]
    return paths

def copy(dest):
    dest=Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(f"A new path is required: {dest}")
    if dest.is_relative_to(ROOT):
        raise ValueError("Use a separate sibling directory, e.g. ../experiment-clean")
    items=required()+[Path(k) for k in OPTIONAL if (ROOT/k).is_file()]
    for rel in items:
        if not (ROOT/rel).is_file() or not (ROOT/rel).resolve().is_relative_to(ROOT):
            raise ValueError(rel)
    dest.mkdir(parents=True)
    for rel in items:
        (dest/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dest/rel)
    print(f"Created {dest} with {len(items)} files. Set WGM_LOCAL_DIR or authenticate to the dataset separately.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    copy(p.parse_args().dest)

