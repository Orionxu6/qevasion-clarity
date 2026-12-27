"""Fixed-budget experiments. Select epochs on inner validation; keep test scores out of training."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.common import pretrained
from src.common import (ROOT, RESULTS, C2I, EVASION_TO_CLARITY, CLARITY, EVASION,
                        WGM_LABELS, log, metrics, save_json, set_seed)
from src.roberta import (CFG, DEVICE, MultiHead, PairData, ChunkData, make_collate,
                         predict, prep_qevasion, prep_wgm, pred_frame)

LABS = {"clarity": CLARITY, "evasion": EVASION, "refusal": WGM_LABELS}
PARENT = np.array([C2I[EVASION_TO_CLARITY[e]] for e in EVASION])
SUM = np.eye(3, dtype=np.float64)[PARENT]
CHUNKS = ("first", "chunk", "repeat")
MODES = ("single", "weighted", "answer", "dual", "fine", "hier", *CHUNKS, "base", "warm")
OUT = Path(RESULTS) / "study"
SAVED = Path(ROOT) / "scratch"
def heads_for(mode):
    if mode in ("base", "warm"):
        return ["refusal"]
    if mode in ("single", "weighted", "answer"):
        return ["clarity"]
    if mode in ("fine", "hier"):
        return ["evasion"]
    return ["clarity", "evasion"]

def readouts(p):
    q = {}
    if "clarity" in p:
        q["direct"] = p["clarity"]
    if "evasion" in p:
        q.update(fine=p["evasion"], marginal=p["evasion"] @ SUM,
                 hard=SUM[p["evasion"].argmax(1)])
    if "refusal" in p:
        q["target"] = p["refusal"]
    return q

def evaluate(df, p):
    res = {}
    for k, x in readouts(p).items():
        h = {"fine": "evasion", "target": "refusal"}.get(k, "clarity")
        y = df[f"_y_{h}"].to_numpy()
        ok = y >= 0
        res[k] = metrics(y[ok], x[ok].argmax(1), LABS[h])
    return res

def val_scores(df, p):
    s = {k: v["macro_f1"] for k, v in evaluate(df, p).items()}
    if "direct" in s and "fine" in s:
        s["joint"] = (s["direct"] + s["fine"]) / 2
    return s

def sha_names(df):
    return hashlib.sha256(("\n".join(df.uid) + "\n").encode()).hexdigest()

def param_hash(mod):
    h = hashlib.sha256()
    for k, v in mod.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class RepeatData(ChunkData):
    """The same first window as ChunkData; insert the original question at every start."""
    def __init__(self, df, tok, max_len, heads, stride, max_chunks):
        self.items, self.n_chunks, self.truncated = [], [], []
        prefix = ("Question: " + df.text_a + "\nAnswer:").tolist()
        answers = (" " + df.text_b).tolist()
        tokenize = lambda xs: tok(xs, add_special_tokens=False, verbose=False)["input_ids"]
        for k, (q, a, whole) in enumerate(zip(tokenize(prefix), tokenize(answers),
                                              tokenize([x + y for x, y in zip(prefix, answers)]))):
            assert q + a == whole
            n = max_len - 2 - len(q)
            if n < stride:
                raise ValueError(f"Question too long to preserve stride for {df.uid.iloc[k]}")
            chunks, start = [], 0
            while True:
                chunks.append([tok.cls_token_id] + q + a[start:start+n] + [tok.sep_token_id])
                if start+n >= len(a) or len(chunks) == max_chunks:
                    break
                start += stride
            self.items.append({"chunks": chunks, **{f"y_{h}": int(df[f"_y_{h}"].iloc[k]) for h in heads}})
            self.n_chunks.append(len(chunks))
            self.truncated.append(start + n < len(a))

class AnswerData(PairData):
    def __init__(self, df, tok, max_len, heads):
        ids = tok(df.text_b.tolist(), add_special_tokens=False, verbose=False)["input_ids"]
        self.truncated = [len(row) + 2 > max_len for row in ids]
        self.enc = {"input_ids": [[tok.cls_token_id] + row[:max_len-2] + [tok.sep_token_id] for row in ids]}
        self.labels = {h: df[f"_y_{h}"].tolist() for h in heads}

def dataset(df, tok, mode, heads=None):
    heads = heads or heads_for(mode)
    params = (df, tok, CFG["roberta"]["max_length"], heads)
    if mode == "answer":
        return AnswerData(*params)
    if mode in CHUNKS:
        cls = RepeatData if mode == "repeat" else ChunkData
        cfg = CFG["chunk"]
        return cls(*params, cfg["stride"], 1 if mode == "first" else cfg["max_chunks"])
    return PairData(*params)

def hide_question(ds,tok):
    """Change segment A only, after the standard tokenizer has already truncated the pair."""
    assert isinstance(ds,PairData) and tok.is_fast and tok.mask_token_id is not None
    for i,ids in enumerate(ds.enc["input_ids"]):
        roles=ds.enc.sequence_ids(i)
        assert len(roles)==len(ids) and 0 in roles and 1 in roles
        assert roles[0] is None and roles[-1] is None
        for j,role in enumerate(roles):
            if role==0:
                ids[j]=tok.mask_token_id
    return ds

def equal_step_indices(n,total,seed):
    assert total>=n>=1
    q,r=divmod(total,n)
    keep=np.random.default_rng([seed,2026,1227,5]).permutation(n)[:r]
    order=np.r_[np.tile(np.arange(n),q),keep]
    counts=np.bincount(order,minlength=n)
    assert len(order)==total and counts.min()>=1 and counts.max()-counts.min()<=1
    return order.tolist()

def source_state(seed):
    tag = f"single_s{seed}"
    trained = json.loads((OUT/tag/"run.json").read_text())
    epoch = trained["chosen"]["direct"]
    return SAVED/tag/f"ep{epoch}.pt"

def load_weights(model, pt, encoder_only=False):
    weights = torch.load(pt, map_location="cpu", weights_only=True)
    if encoder_only:
        model.encoder.load_state_dict({k[8:]: v for k, v in weights.items() if k.startswith("encoder.")})
    else:
        model.load_state_dict(weights)

def initialize_inference_encoder(model):
    """Only replace embeddings and 24 Transformer blocks. Leave the unused pooler and new head alone."""
    from safetensors.torch import load_file
    path=Path("checkpoints/mnli/model.safetensors")
    state=load_file(str(path),device="cpu")
    prefixes=("roberta.embeddings.","roberta.encoder.")
    dst=model.encoder.state_dict()
    saved={k.removeprefix("roberta."):v for k,v in state.items()
           if k.startswith(prefixes) and k.removeprefix("roberta.") in dst}
    assert set(saved)=={k for k in dst if k.startswith(("embeddings.","encoder."))}
    assert len(saved)>380 and model.encoder.config.num_hidden_layers==24
    assert all(dst[k].shape==v.shape for k,v in saved.items())
    missing,unexpected=model.encoder.load_state_dict(saved,strict=False)
    assert not unexpected and all(k.startswith("pooler.") for k in missing)

def make_model(mode, seed, scale=None):
    r = CFG["roberta"]
    chunk = mode in CHUNKS
    set_seed(seed)
    name = "checkpoints/large" if scale in ("large","mnli") else r["model_name"]
    model = MultiHead(name, {h:len(LABS[h]) for h in heads_for(mode)}, r["dropout"],
                      chunked=chunk, grad_ckpt=chunk or scale is not None)
    assert model.encoder.config.hidden_size == (1024 if scale in ("large","mnli") else 768)
    if scale=="mnli":
        assert mode=="single"
        initialize_inference_encoder(model)
    if mode == "warm":
        load_weights(model, source_state(seed), encoder_only=True)
    return model.to(DEVICE)

def write_predictions(path, df, heads, p):
    frame = pred_frame(df, p, heads, LABS)
    if "evasion" in heads:
        q = readouts(p)
        for x in ("hard","marginal"):
            frame["pred_"+x] = np.asarray(CLARITY)[q[x].argmax(1)]
        for j, lab in enumerate(CLARITY):
            frame["p_marginal_"+lab] = q["marginal"][:, j]
    # Preserve fp32 softmax exactly when reloading with double precision.
    frame.to_csv(path, index=False, float_format="%.16g")

def run(mode, seed, tr, va, te, tag, paired=None, scale=None, control=None, mechanism=False):
    if mechanism:
        assert mode=="single" and paired in ("p0","p1","p2","u","c")
        assert "_fold" in tag and seed in (13,42,87)
        assert paired in ("u","c") or seed!=42
    else:
        assert paired not in ("u","c")
    if control:
        assert mode in ("single","base") and paired is None and scale is None
        assert control in ("hide","budget")
        assert control!="budget" or mode=="base"
    if scale:
        assert mode in ("single","first","chunk") and paired is None
    if paired:
        assert mode=="single" and scale is None
    assert not any(d.uid.duplicated().any() for d in [tr, va, te])
    assert not set(tr.uid) & (set(va.uid) | set(te.uid)) and not set(va.uid) & set(te.uid)
    start = time.perf_counter()
    chunk = mode in CHUNKS
    heads = heads_for(mode)
    is_target = "refusal" in heads
    r = dict(CFG["roberta"])
    if is_target:
        r.update(CFG["transfer_roberta"])
    if chunk:
        r.update(CFG["chunk"])
        if mode == "first":
            r["max_chunks"] = 1
    if scale:
        r.update(lr=1e-5,batch_size=2,grad_accum=8)
        if scale in ("large","mnli"):
            r["model_name"]="checkpoints/large"
    r.pop("patience", None)
    out, folder = OUT/tag, SAVED/tag
    if mechanism:
        out, folder = OUT.parent/"weighting"/tag, SAVED/"weighting"/tag
    out.mkdir(exist_ok=True, parents=True)
    folder.mkdir(exist_ok=True, parents=True)
    if (out/"run.json").exists():
        raise FileExistsError(f"{tag}: use the existing completed result or give a new tag")
    bs, acc = r["batch_size"], r["grad_accum"]
    batch = bs * acc
    amp = r["fp16"] and DEVICE.type == "cuda"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tok = pretrained(AutoTokenizer, r["model_name"])
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = make_model(mode, seed, scale)
    record = dict(tag=tag, mode=mode, seed=seed, settings=r, heads=heads,
                  param_count=sum(p.numel() for p in model.parameters()),
                  head_init=param_hash(model.heads), device=str(DEVICE),
                  encoder_revision=getattr(model.encoder.config, "_commit_hash", None),
                  gpu=torch.cuda.get_device_name() if DEVICE.type=="cuda" else None,
                  source=str(source_state(seed).relative_to(ROOT)) if mode=="warm" else None,
                  sizes={k:len(d) for k,d in zip(("train","val","test"),(tr,va,te))},
                  order_hash={k:sha_names(d) for k,d in zip(("train","val","test"),(tr,va,te))})
    log(f"{tag} {record['gpu']} n={record['sizes']} effective batch={batch} fp16={amp}")
    record.update(scale=scale, paired=paired, hidden=model.encoder.config.hidden_size,
                  gradient_checkpointing=bool(chunk or scale is not None))
    if scale in ("large","mnli"):
        record["encoder_revision"]=json.loads(Path(f"configs/checkpoints/{scale}.json").read_text())["revision"]
        if scale=="mnli":
            record["source"]="checkpoints/mnli/model.safetensors"
    def pair_frame(frame):
        z=dataset(frame,tok,mode)
        if control=="hide":
            return hide_question(z,tok)
        return z
    if control:
        record["control"]=control
    if paired:
        from .paired import CommonPrefix, PairBatches, extra_loss, fractions
        ds = CommonPrefix(tr, tok, r["max_length"])
    else:
        ds = pair_frame(tr)
        if control=="budget":
            from .splits import wgm_frames
            full=wgm_frames(seed,100)[0]
            assert len(full)==34147 and set(tr.uid)<set(full.uid)
            schedule=equal_step_indices(len(ds),len(full),seed)
            record["exposure_hash"]=sha_names(tr.iloc[schedule])
            record["exposures_per_epoch"]=len(schedule)
            ds=torch.utils.data.Subset(ds,schedule)
    collate = make_collate(tok.pad_token_id, heads, chunk)
    def evaluation_loader(frame):
        return DataLoader(pair_frame(frame), batch_size=4 if chunk else 32,
                          shuffle=False, collate_fn=collate)
    val = evaluation_loader(va)
    train = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=lambda b: b,
                       generator=torch.Generator().manual_seed(seed))
    if paired:
        assert bs%2==0
        train = PairBatches(tr, ds, seed, batch)
        record["eligible_pairs"]=len(train.edges)
    no_decay = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW([{"params":[p for n,p in model.named_parameters()
                                        if any(key in n for key in no_decay)==exclude],
                                "weight_decay": 0. if exclude else r["weight_decay"]}
                             for exclude in (False,True)], lr=r["lr"])
    nsteps = len(train)*r["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(nsteps*r["warmup_ratio"]), nsteps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weight = None
    if mode == "weighted":
        counts = np.bincount(tr["_y_clarity"].to_numpy(), minlength=3)
        assert min(counts)>0
        w = len(tr)/(3*counts)
        record["weights"] = w.tolist()
        weight = torch.as_tensor(w, dtype=torch.float32, device=DEVICE)
    par = torch.as_tensor(PARENT, device=DEVICE)
    assert all((tr[f"_y_{h}"] >= 0).all() for h in heads)
    if mode == "hier":
        assert np.all(PARENT[tr._y_evasion.to_numpy()] == tr._y_clarity.to_numpy())
    history = []
    ttrain = time.perf_counter()
    for ep in range(1,r["epochs"]+1):
        model.train()
        t0 = time.perf_counter()
        tot = 0.
        skipped = 0
        if mechanism:
            counts_extra=[0,0,0]
            counts_all=[0,0,0]
            count_moves=0.
            clipped=0
        for items in train:
            if mechanism:
                flags,n,c,ws=fractions(items,paired if paired in ("u","c") else "c")
                counts_all=[a+b for a,b in zip(counts_all,n)]
                counts_extra=[a+b for a,b in zip(counts_extra,c)]
                count_moves+=sum(u for u,h in zip(ws,flags) if not h)
            opt.zero_grad(set_to_none=True)
            # Normalize over the whole effective batch, even for unequal weights and the final short batch.
            denom = sum(w[x["y_clarity"]] for x in items) if weight is not None else len(items)
            for j in range(0,len(items),bs):
                b = collate(items[j:j+bs])
                kw = {k:b[k].to(DEVICE) for k in ("input_ids","attention_mask")}
                if chunk:
                    kw.update(owner=b["owner"], n=b["n"])
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
                    z = model(**kw)
                y = {h:b["y_"+h].to(DEVICE) for h in heads}
                loss = sum(F.cross_entropy(z[h].float(), y[h], weight=weight, reduction="sum")
                           for h in heads)
                if mode == "hier":
                    logp = z["evasion"].float().log_softmax(-1)
                    ok = par[None,:] == par[y["evasion"]][:,None]
                    loss -= torch.logsumexp(logp.masked_fill(~ok, -torch.inf), -1).sum()
                if paired:
                    loss += extra_loss(z["clarity"].float(),y["clarity"],items[j:j+bs],paired)
                loss = loss / float(denom)
                scaler.scale(loss).backward()
                tot += loss.detach().item()*len(items)
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if mechanism:
                clipped+=int(norm.item()>1 and math.isfinite(norm.item()))
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
            else:
                sched.step()
        opt.zero_grad(set_to_none=True)
        if not math.isfinite(tot):
            raise FloatingPointError("non-finite training loss")
        t1 = time.perf_counter()
        pv = predict(model,val,heads)
        assert all(np.isfinite(x).all() for x in pv.values())
        vs = val_scores(va,pv)
        t2 = time.perf_counter()
        write_predictions(out/f"ep{ep}_val.csv", va, heads, pv)
        history.append(dict(epoch=ep, train_loss=tot/len(ds), val=vs, skipped_amp_steps=skipped,
                            train_sec=round(t1-t0,3), val_sec=round(t2-t1,3)))
        if mechanism:
            history[-1].update(labels=counts_all,paired_members=counts_extra,
                               finite_norm_above_one=clipped)
            if paired in ("u","c"):
                history[-1]["transferred"]=count_moves
        log(f"{tag} epoch {ep} loss {tot/len(ds):.4f} val " +
            " ".join(f"{k}={v:.4f}" for k,v in vs.items()) + f" {t2-t0:.1f}s AMP skipped={skipped}")
        # Keep only states that currently win at least one rule. max breaks ties at the earliest epoch.
        chosen = {k:max(history,key=lambda row:row["val"][k])["epoch"] for k in vs}
        if ep in chosen.values():
            torch.save(model.state_dict(),folder/f"ep{ep}.pt")
        for old in folder.glob("ep*.pt"):
            if int(old.stem[2:]) not in chosen.values():
                old.unlink()
        save_json(dict(history=history,chosen=chosen),out/"progress.json")
    # The outer split is first scored after all selection rules are fixed.
    record.update(history=history, chosen=chosen, loop_sec=round(time.perf_counter()-ttrain,3),
                  planned_steps=nsteps, effective_batch=batch, test={}, test_sec={})
    if paired:
        record["pairing"]=train.records
    del opt, sched, train, val
    test = evaluation_loader(te)
    for ep in sorted(set(chosen.values())):
        load_weights(model,folder/f"ep{ep}.pt")
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pt = predict(model,test,heads)
        record["test_sec"][ep] = round(time.perf_counter()-t0,3)
        assert all(np.isfinite(x).all() for x in pt.values())
        write_predictions(out/f"ep{ep}_test.csv", te, heads, pt)
        record["test"][ep] = evaluate(te,pt)
    if DEVICE.type == "cuda":
        record.update(peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),
                      peak_reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,1))
    record["wall_sec"] = round(time.perf_counter()-start,3)
    save_json(record,out/"run.json")
    log(f"{tag} select={chosen} {record['wall_sec']}s allocated peak={record.get('peak_allocated_MiB')} MiB")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=MODES)
    p.add_argument("seed",type=int)
    p.add_argument("--tag")
    p.add_argument("--control",choices=("hide","budget"))
    p.add_argument("--paired",choices=("p0","p1","p2","u","c"))
    p.add_argument("--mechanism",action="store_true",help="Supplement: training-pool five-fold runs only")
    p.add_argument("--scale",choices=("base","large","mnli"))
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--pct", type=int, choices=(10,30,100))
    args = p.parse_args()
    assert "SMOKE" not in os.environ, "remove SMOKE to avoid accidental partial experiments"
    mode, seed = args.mode, args.seed
    if args.mechanism:
        assert args.fold is not None and args.tag is None and args.mode=="single"
        assert args.scale is None and args.control is None and args.pct is None
    tag = f"{mode}_s{seed}"
    if mode in ("base","warm"):
        if args.pct is None:
            data = prep_wgm()
            tag = "old9k_"+tag
        else:
            from .splits import wgm_frames
            data = wgm_frames(seed,args.pct)
            tag = f"w{args.pct}_"+tag
    elif args.fold is not None:
        from .splits import qe_fold
        data = qe_fold(args.fold)
        tag = f"fold{args.fold}_"+tag
    else:
        data = prep_qevasion(heads_for(mode))
    if args.paired:
        tag = f"{args.paired}_"+tag
    if args.scale:
        tag = f"scale_{args.scale}_"+tag
    if args.control:
        assert args.fold is None
        if args.control=="budget":
            assert mode=="base" and args.pct==10
            tag=f"w10_budget_s{seed}"
        elif mode=="base":
            assert args.pct==100
            tag=f"w100_hide_s{seed}"
        else:
            assert mode=="single"
            tag=f"hide_s{seed}"
    run(mode,seed,*data,args.tag or tag,paired=args.paired,scale=args.scale,control=args.control,mechanism=args.mechanism)

if __name__=="__main__":
    main()
