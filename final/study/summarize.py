"""Rebuild every reported table from text-free outputs. Requires no GPU or model files."""
import argparse
from pathlib import Path
from src.common import RESULTS
from . import audit,results,transfer_results,robustness,probe_results,pair_eval
from . import length_only,length_balance,readout,handoff,verify_derived
from .choice import write_choice
from .stats import test_stats

def rebuild(root,partial=False):
    root=Path(root).resolve()
    (root/"tables").mkdir(parents=True,exist_ok=True)
    audit.js.cache_clear()
    audit.read.cache_clear()
    test_stats()
    if not partial:
        for family in ("main",):
            write_choice(root,family)
    audit.run(root,partial)
    panel,choices=results.qepanels(root,partial=partial)
    transfer=transfer_results.transfer(root,partial=partial)
    from . import shift
    shift.run(root,partial=partial)
    if (root/"diagnostics/position/complete.json").is_file():
        from . import position
        position.report(root)
    print("Completed score panels",len(panel),len(transfer),flush=True)
    if not partial:
        from . import seven_eval, window_eval, frozen_eval, combine
        from . import tie_bounds,tie_certificate
        tie_bounds.run(root)
        tie_certificate.run(root)
        tie_bounds.window_folds(root)
        seven_eval.build(root)
        window_eval.table(root,main_only=True)
        frozen_eval.run(root,main_only=True)
        if (root/"frozen/subspace").is_dir():
            from . import subspace
            subspace.report(root)
        robustness.oof(root)
        if (root/"checks/qe_pool_cues.csv").exists():
            from . import subgroups
            subgroups.run(root)
        if (root/"fold_external/predictions.csv").is_file():
            combine.from_archive(root)
        else:
            combine.run(root)  # Only for a fresh reproduction directory.
        robustness.speakers(root,include_scale=False)
        probe_results.run(root,panel,choices)
    robustness.source(root,partial=partial)
    pair_eval.run(root,choices,partial=partial)
    readout.run(root,partial=partial)
    if not partial:
        from . import costs
        costs.run(root)
        from . import origin_eval
        origin_eval.run(root)
        from . import alignment
        alignment.run(root,choices)

        from . import shuffle_eval
        shuffle_eval.run(root)
    if not (root/"tables/length_only.csv").exists():
        length_only.run(root)
    length_balance.balance(root,transfer)
    handoff.run(root,partial=partial)
    if "main" in choices:
        from .cases import pick
        pick(root)
    verify_derived.run(root,partial=partial)
    print("Completed", "development preview" if partial else "full audit and rebuild",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(RESULTS))
    p.add_argument("--partial",action="store_true",help="Development: all CPU controls ready, some neural configurations pending")
    a=p.parse_args()
    if not __debug__: raise RuntimeError("Please re-run without -O. Assertions check each file.")
    rebuild(a.root,a.partial)
