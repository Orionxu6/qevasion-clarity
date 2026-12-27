"""Prepare a public-safe result snapshot. Never publish private raw data or fitted weights."""
from pathlib import Path
import argparse
import secrets
import json
import gzip
import re
import shutil
import pandas as pd
from src.common import RESULTS,ROOT,save_json
from .audit import js,digest,read

EXCLUDED={"changed_predictions.csv","length_weights.csv","table1_data_stats.csv"}
APPROVED_TABLES=set("""
position position_comparisons position_interaction
target_by_length target_by_length_runs target_shift target_shift_runs target_pairs target_pairs_runs
shuffle shuffle_runs
alignment alignment_runs alignment_comparisons
annotation_votes assignment assignment_comparisons assignment_runs confusion direct_mapping
space_geometry space_runs space_draws space_scores space_comparisons
tight tight_questions tight_comparisons tight_draws tight_runs
frozen frozen_questions frozen_comparisons frozen_draws frozen_runs frozen_sizes zero_source zero_source_runs zero_comparisons
fine_windows fine_windows_diffs fine_tie_bounds fine_tie_samples fine_tie_seeds fine_results fine_results_runs head_agreement hierarchy hierarchy_comparisons hierarchy_runs
length_bands length_only qe_comparisons qe_results qe_results_runs qe_slices qe_slices_runs
readout_comparisons readout_parameters readouts readouts_runs resource_use source
source_comparisons source_runs wgm wgm_comparisons wgm_length_balance wgm_length_balance_runs
wgm_prevalence wgm_runs matched_scale validation_main validation_speakers validation_speakers_runs
input_limits input_histogram origin_inputs origin_overall origin_overall_runs origin_comparisons origin_schedule origin_validation
compute_runs compute_groups combined combined_comparisons fold_inference oof_windows oof_window_comparisons
oof_slices oof_folds oof_pooled oof_speakers oof_mean oof_comparisons natural natural_runs natural_differences
probes probes_runs window_effects window_effects_runs window_comparisons seven_folds seven_means seven_scores seven_comparisons seven_sizes seven_schedule
""".split())
CHECK_FILES="""baseline_rebuild.json subspace.json fine_tie_certificate.json lexical_replay.json shuffle.json field_match.json origin.json combined.json frozen.json audit.json seven.json window_effects.json derived.json handoff.json near_overlap.json
source_splits.json splits.json units.json rebuilt_vs_recovered.json""".split()
def anonymize(df,task):
    # Input-free surrogate row numbers. Only matching within one task is meaningful.
    # Shuffle anew at export and do not save the map. Public row IDs have no relation
    # to the dataset index, but a person holding exact model outputs can still link vectors.
    df=df.copy()
    mapping=list(df.uid.unique())
    secrets.SystemRandom().shuffle(mapping)
    keys={uid:f"{task}-{i+1:04d}" for i,uid in enumerate(mapping)}
    df.insert(2,"row",df.uid.map(keys))
    cols=["model","seed","row","prediction"]+[c for c in df if c.startswith(("p_","source_p_"))]
    assert not any(c in cols for c in ("gold","uid","label","answer","question"))
    out=df[cols].sort_values(["model","seed","row"])
    assert not out.duplicated(["model","seed","row"]).any()
    return out

def safe_copy(src,to):
    if not src.is_file(): raise FileNotFoundError(src)
    to.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,to)

def export(root,dest,partial=False):
    root=Path(root).resolve()
    dest=Path(dest).resolve()
    assert dest!=root and root not in dest.parents and dest not in root.parents
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Please choose a new output directory: {dest}")
    if not partial:
        assert not js(root/"checks/audit.json")["remaining"]
        assert js(root/"checks/derived.json")["oof_files"]==19
        assert (root/"tables/choice_main.json").is_file() and (root/"tables/matched_scale.csv").is_file()
    for csv in (root/"tables").glob("*.csv"):
        if csv.name in EXCLUDED:continue
        assert csv.stem in APPROVED_TABLES,csv.name
        fields=set(pd.read_csv(csv,nrows=0).columns)
        assert not fields.intersection({"uid","text_a","text_b","url","title","president","prompt",
                                        "response","answer","question","interview_answer"})
        safe_copy(csv,dest/"tables"/csv.name)
    for name in ("choice_main","length_balance","qe_selected","seven_metrics"):
        src=root/f"tables/{name}.json"
        if src.is_file():safe_copy(src,dest/"tables"/src.name)
    for item in CHECK_FILES:
        src=root/"checks"/item
        if item=="splits.json" and src.is_file():
            hashes=js(src)["wgm"]["parquet_sha256"]
            if any(not re.fullmatch(r"(train|test)/wildguard_\1(?:-\d{5})?\.parquet",k)
                   or not re.fullmatch("[0-9a-f]{64}",v) for k,v in hashes.items()):
                raise ValueError("Rebuild split checks with canonical file keys before export.")
        if src.is_file(): safe_copy(src,dest/"checks"/item)
    for name in ("all_splits.sha256","environment.txt","requirements-lock.txt"):
        safe_copy(root/"env"/name,dest/"environment"/name)
    if (root/"env/pro-compute.txt").is_file():
        safe_copy(root/"env/pro-compute.txt",dest/"environment/pro-compute.txt")
    tracked=root/"analysis/field_profile.json"
    if tracked.is_file():safe_copy(tracked,dest/"checks"/tracked.name)
    for task in ("qe","wgm"):
        d=read(root/f"selected/{task}/predictions.csv")
        anon=anonymize(d,task)
        target=dest/task
        target.mkdir(exist_ok=True,parents=True)
        enc=anon.to_csv(index=False,float_format="%.16g",lineterminator="\n").encode("utf8")
        (target/"predictions.csv.gz").write_bytes(gzip.compress(enc,compresslevel=7,mtime=0))
        safe_copy(root/f"selected/{task}/metrics.json",target/"metrics.json")
        # One immediately viewable prediction file per task.
        name="main_representative" if task=="qe" else "w100_base_ensemble"
        row=anon[anon.model==name]
        if len(row):
            row.dropna(axis=1,how="all").to_csv(target/"predictions.csv",index=False,float_format="%.16g")
        elif not partial:
            raise ValueError(name)
    files={}
    for path in sorted(dest.rglob("*")):
        if not path.is_file():continue
        if path.suffix!=".gz":
            content=path.read_text()
            assert not re.search(r"/Users/|/home/|/mnt/[a-z]/|[A-Za-z]:[\\]|hf_[A-Za-z0-9]{15,}|gh[pousr]_[A-Za-z0-9]{12,}|BEGIN [A-Z ]*PRIVATE KEY|@[a-z0-9]+\.",content,re.I),path.name
        files[path.relative_to(dest).as_posix()]=digest(path)
    save_json({"schema":1,"status":"preview" if partial else "complete","files":files},dest/"manifest.json")
    print("Prepared",len(files),"de-identified result files")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--output",type=Path,default=Path(ROOT)/"report-new")
    p.add_argument("--partial",action="store_true",help="for local development tests only")
    args=p.parse_args()
    if not __debug__:raise RuntimeError("Assertions are required.")
    export(args.root,args.output,args.partial)
