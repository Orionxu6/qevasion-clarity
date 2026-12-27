"""Apply previously selected five-fold models to course test inputs, without changing weights."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import pretrained
from src.common import RESULTS,CLARITY,save_json,log

MEMBERS=("single","dual","hier","p2_single","first","chunk","repeat")
def which(mode,fold):
    tag=f"p2_fold{fold}_single" if mode=="p2_single" else f"fold{fold}_{mode}"
    raw="single" if mode=="p2_single" else mode
    rule="marginal" if mode=="hier" else "direct"
    return tag,raw,rule

def run():
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from src.data import load_split, CFG
    from src.roberta import make_collate,predict
    from .engine import dataset,heads_for,make_model,load_weights,SAVED,readouts,CHUNKS
    from .splits import qe_fold
    root=Path(RESULTS)
    home=root/"fold_external"
    home.mkdir(exist_ok=True,parents=True)
    tok=pretrained(AutoTokenizer, CFG["roberta"]["model_name"])
    test=load_split("qevasion_test")[["uid","text_a","text_b"]].copy()
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    for f in range(5):
        outer=qe_fold(f)[2]
        for name in MEMBERS:
            start=time.monotonic()
            tag,mode,rule=which(name,f)
            seed=42
            stamp=f"{tag}_s{seed}"
            info=root/"study"/stamp
            hist=json.loads((info/"progress.json").read_text())
            ep=hist["chosen"][rule]
            assert ep==max(hist["history"],key=lambda row:row["val"][rule])["epoch"]
            model=make_model(mode,seed)
            load_weights(model,SAVED/stamp/f"ep{ep}.pt")
            heads=heads_for(mode)
            def infer(frame):
                d=frame[["uid","text_a","text_b"]].copy()
                for h in heads:d["_y_"+h]=0
                dl=DataLoader(dataset(d,tok,mode),batch_size=4 if mode in CHUNKS else 32,
                              shuffle=False,collate_fn=make_collate(tok.pad_token_id,heads,mode in CHUNKS))
                return readouts(predict(model,dl,heads))[rule].astype(float)
            ref=pd.read_csv(info/f"ep{ep}_test.csv",float_precision="round_trip")
            assert outer.uid.tolist()==ref.uid.tolist()
            head="marginal" if rule=="marginal" else "clarity"
            a=ref[[f"p_{head}_"+c for c in CLARITY]].to_numpy()
            b=infer(outer)
            err=float(np.max(np.abs(a-b)))
            assert err<=1e-6 and np.array_equal(a.argmax(1),b.argmax(1)),(stamp,err)
            y=infer(test)
            assert np.isfinite(y).all() and y.shape==(308,3)
            result=pd.DataFrame(dict(id=test.uid,prediction=np.asarray(CLARITY)[y.argmax(1)],
                                     **{"p_"+c:y[:,j] for j,c in enumerate(CLARITY)}))
            result.to_csv(home/f"{stamp}.csv",index=False,float_format="%.17g")
            save_json(dict(tag=stamp,mode=name,fold=f,seed=seed,rule=rule,epoch=ep,outer_rows=len(b),
                           test_rows=len(test),replay_max_error=err,seconds=time.monotonic()-start),
                      home/f"{stamp}.json")
            log(f"{stamp}, {rule}, epoch {ep}: {len(b)} outer rows verified, {len(y)} external")
            del model
if __name__=="__main__":run()
