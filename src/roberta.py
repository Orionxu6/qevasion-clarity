"""RoBERTa sentence-pair fine-tuning (baseline B), multi-head extension and
chunked max-pooling encoder (after Stefan & Nisioi, 2026).

Examples
  python -m src.roberta --task qevasion --mode single --seed 42 --save_model
  python -m src.roberta --task qevasion --mode dual   --seed 42
  python -m src.roberta --task qevasion --mode chunk  --seed 42
  python -m src.roberta --task wgm      --seed 42                 # retrain on WildGuardMix
  python -m src.roberta --task transfer --load results/models/qevasion_single_s42   # direct transfer
"""
import argparse
import copy
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .adapter import load_adapter
from .common import (C2I, CLARITY, E2I, EVASION, EVASION_TO_CLARITY, RESULTS, ROOT, WGM_LABELS,
                     lenient_metrics, load_json, log, metrics, save_json, set_seed)
from .data import load_split

CFG = load_json(os.path.join(ROOT, "configs", "default.json"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("SMOKE") == "1"  # tiny run to check the code path end to end
if SMOKE:
    CFG["roberta"]["epochs"] = 1
    CFG["transfer_roberta"]["epochs"] = 1


def _smoke(*dfs):
    return [d.head(48).reset_index(drop=True) for d in dfs] if SMOKE else list(dfs)


# ----------------------------------------------------------------------------- data
class PairData(Dataset):
    """Standard pair encoding: <s> question </s></s> answer </s>, answer truncated."""

    def __init__(self, df, tok, max_len, heads):
        self.enc = tok(df["text_a"].tolist(), df["text_b"].tolist(), truncation="longest_first",
                       max_length=max_len)
        self.labels = {h: df[f"_y_{h}"].tolist() for h in heads}
        self.truncated = [len(x) >= max_len for x in self.enc["input_ids"]]

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {"input_ids": self.enc["input_ids"][i]}
        item.update({f"y_{h}": v[i] for h, v in self.labels.items()})
        return item


class ChunkData(Dataset):
    """Paper-style input 'Question: {Q}\\nAnswer: {A}', split into overlapping
    windows (510 tokens + <s> </s>, stride 256), at most max_chunks per sample."""

    def __init__(self, df, tok, max_len, heads, stride, max_chunks):
        self.items, body = [], max_len - 2
        texts = ("Question: " + df["text_a"] + "\nAnswer: " + df["text_b"]).tolist()
        ids_all = tok(texts, add_special_tokens=False)["input_ids"]
        self.n_chunks = []
        for k, ids in enumerate(ids_all):
            chunks, start = [], 0
            while True:
                w = ids[start:start + body]
                chunks.append([tok.cls_token_id] + w + [tok.sep_token_id])
                if start + body >= len(ids) or len(chunks) == max_chunks:
                    break
                start += stride
            self.n_chunks.append(len(chunks))
            item = {"chunks": chunks}
            item.update({f"y_{h}": int(df[f"_y_{h}"].iloc[k]) for h in heads})
            self.items.append(item)
        self.truncated = [len(ids) > body + stride * (max_chunks - 1) for ids in ids_all]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id, heads, chunked):
    def collate(batch):
        seqs = [c for b in batch for c in b["chunks"]] if chunked else [b["input_ids"] for b in batch]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        out = {"input_ids": ids, "attention_mask": att}
        if chunked:
            out["owner"] = torch.tensor([k for k, b in enumerate(batch) for _ in b["chunks"]])
            out["n"] = len(batch)
        for h in heads:
            out[f"y_{h}"] = torch.tensor([b[f"y_{h}"] for b in batch], dtype=torch.long)
        return out
    return collate


# ---------------------------------------------------------------------------- model
class MultiHead(nn.Module):
    def __init__(self, name, heads, dropout, chunked=False, grad_ckpt=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        if grad_ckpt:
            self.encoder.gradient_checkpointing_enable()
        hid = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({h: nn.Linear(hid, n) for h, n in heads.items()})
        self.chunked = chunked

    def forward(self, input_ids, attention_mask, owner=None, n=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        if self.chunked:  # element-wise max over each sample's chunk vectors
            pooled = torch.full((n, h.size(1)), float("-inf"), device=h.device, dtype=h.dtype)
            pooled = pooled.scatter_reduce(0, owner.to(h.device).unsqueeze(1).expand_as(h), h,
                                           reduce="amax", include_self=True)
            h = pooled
        h = self.drop(h)
        return {k: head(h) for k, head in self.heads.items()}


# ------------------------------------------------------------------------- training
@torch.no_grad()
def predict(model, loader, heads):
    model.eval()
    probs = {h: [] for h in heads}
    for b in loader:
        kw = {k: b[k].to(DEVICE) for k in ("input_ids", "attention_mask")}
        if "owner" in b:
            kw.update(owner=b["owner"], n=b["n"])
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            out = model(**kw)
        for h in heads:
            probs[h].append(torch.softmax(out[h].float(), -1).cpu().numpy())
    return {h: np.concatenate(v) for h, v in probs.items()}


def score(probs, df, heads, labelsets, select):
    s = {}
    for h in heads:
        m = df[f"_y_{h}"] >= 0
        s[h] = metrics(df.loc[m, f"_y_{h}"], probs[h][m.values].argmax(1), labelsets[h])["macro_f1"]
    return float(np.mean([s[h] for h in select])), s


def train(df_tr, df_va, heads, labelsets, select, mode, seed, rcfg, ccfg, tag, class_weight=False):
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tok = AutoTokenizer.from_pretrained(rcfg["model_name"])
    chunked = mode == "chunk"
    if chunked:
        mk = lambda d: ChunkData(d, tok, rcfg["max_length"], heads, ccfg["stride"], ccfg["max_chunks"])
        bs, accum = ccfg["batch_size"], ccfg["grad_accum"]
    else:
        mk = lambda d: PairData(d, tok, rcfg["max_length"], heads)
        bs, accum = rcfg["batch_size"], rcfg["grad_accum"]
    ds_tr, ds_va = mk(df_tr), mk(df_va)
    col = make_collate(tok.pad_token_id, heads, chunked)
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=col, generator=g)
    dl_va = DataLoader(ds_va, batch_size=bs * 4 if not chunked else 4, shuffle=False, collate_fn=col)

    model = MultiHead(rcfg["model_name"], {h: len(labelsets[h]) for h in heads}, rcfg["dropout"],
                      chunked=chunked, grad_ckpt=chunked).to(DEVICE)
    no_decay = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
               "weight_decay": rcfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
               "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=rcfg["lr"])
    steps = math.ceil(len(dl_tr) / accum) * rcfg["epochs"]
    sched = get_linear_schedule_with_warmup(opt, int(rcfg["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=rcfg["fp16"] and DEVICE.type == "cuda")
    ce = {}
    for h in heads:
        w = None
        if class_weight:  # sklearn-style "balanced": n / (k * count_c)
            y = df_tr[f"_y_{h}"]; y = y[y >= 0]
            cnt = np.bincount(y, minlength=len(labelsets[h])).astype(float)
            w = torch.tensor(len(y) / (len(cnt) * np.maximum(cnt, 1)), dtype=torch.float, device=DEVICE)
        ce[h] = nn.CrossEntropyLoss(weight=w, ignore_index=-100)

    best, best_state, bad, history = -1, None, 0, []
    t_start = time.time()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, rcfg["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        opt.zero_grad()
        for i, b in enumerate(dl_tr):
            kw = {k: b[k].to(DEVICE) for k in ("input_ids", "attention_mask")}
            if chunked:
                kw.update(owner=b["owner"], n=b["n"])
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16,
                                enabled=rcfg["fp16"] and DEVICE.type == "cuda"):
                out = model(**kw)
                loss = sum(ce[h](out[h].float(), b[f"y_{h}"].to(DEVICE)) for h in heads)  # L = Lc + Le
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(dl_tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            tot += loss.item(); nb += 1
        probs = predict(model, dl_va, heads)
        sel, per = score(probs, df_va, heads, labelsets, select)
        history.append({"epoch": ep, "train_loss": tot / nb, "val_select": sel,
                        **{f"val_f1_{h}": v for h, v in per.items()}, "secs": round(time.time() - t0, 1)})
        log(f"[{tag}] epoch {ep}: loss {tot/nb:.4f} val {per} ({time.time()-t0:.0f}s)")
        if sel > best:
            best, bad = sel, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= rcfg["patience"]:
                log(f"[{tag}] early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    info = {"history": history, "best_val_select": best, "train_secs": round(time.time() - t_start, 1),
            "best_epoch": max(history, key=lambda r: r["val_select"])["epoch"],
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE.type == "cuda" else None,
            "truncated_share_train": float(np.mean(ds_tr.truncated)),
            "hidden_size": model.encoder.config.hidden_size,
            "effective_batch": bs * accum}
    return model, tok, info, mk, col


def pred_frame(df, probs, heads, labelsets):
    out = pd.DataFrame({"uid": df["uid"]})
    for h in heads:
        labs = labelsets[h]
        out[f"gold_{h}"] = [labs[i] if i >= 0 else None for i in df[f"_y_{h}"]]
        out[f"pred_{h}"] = [labs[i] for i in probs[h].argmax(1)]
        for j, lab in enumerate(labs):
            out[f"p_{h}_{lab}"] = probs[h][:, j]
    return out


def qevasion_eval(df, probs, heads):
    res = {}
    sets = [list(s) + [g] for s, g in zip(df["ann_clarity"], df["clarity_gold"])]
    if "clarity" in heads:
        yc = probs["clarity"].argmax(1)
        res["clarity"] = metrics(df["_y_clarity"], yc, CLARITY)
        res["clarity_lenient"] = lenient_metrics(sets, [CLARITY[i] for i in yc], CLARITY)
    if "evasion" in heads and "clarity" not in heads:  # evasion-only model: clarity only via taxonomy
        ye = probs["evasion"].argmax(1)
        m = (df["_y_evasion"] >= 0).values
        res["evasion"] = metrics(df.loc[m, "_y_evasion"], ye[m], EVASION)
        esets = [[x for x in a if x is not None] + [g] for a, g in zip(df["ann_evasion"], df["evasion_gold"])]
        res["evasion_lenient"] = lenient_metrics(esets, [EVASION[i] for i in ye], EVASION)
        mapped = np.array([C2I[EVASION_TO_CLARITY[EVASION[i]]] for i in ye])
        res["clarity_via_evasion"] = metrics(df["_y_clarity"], mapped, CLARITY)
    elif "evasion" in heads:
        ye = probs["evasion"].argmax(1)
        m = (df["_y_evasion"] >= 0).values
        res["evasion"] = metrics(df.loc[m, "_y_evasion"], ye[m], EVASION)
        esets = [[x for x in a if x is not None] + [g] for a, g in zip(df["ann_evasion"], df["evasion_gold"])]
        res["evasion_lenient"] = lenient_metrics(esets, [EVASION[i] for i in ye], EVASION)
        mapped = np.array([C2I[EVASION_TO_CLARITY[EVASION[i]]] for i in ye])
        res["clarity_via_evasion"] = metrics(df["_y_clarity"], mapped, CLARITY)  # hierarchical inference
        res["consistency"] = {"agree_rate": float((mapped == yc).mean()),
                              "n_disagree": int((mapped != yc).sum()),
                              "acc_when_agree": float((yc[mapped == yc] == df["_y_clarity"].values[mapped == yc]).mean()),
                              "acc_when_disagree": float((yc[mapped != yc] == df["_y_clarity"].values[mapped != yc]).mean())
                              if (mapped != yc).any() else None}
    return res


def prep_qevasion(heads):
    tr, va, te = load_split("qevasion_train"), load_split("qevasion_val"), load_split("qevasion_test")
    for d in (tr, va, te):
        d["_y_clarity"] = d["clarity_gold"].map(C2I).astype(int)
        d["_y_evasion"] = d["evasion_gold"].map(E2I).fillna(-100).astype(int)
    return _smoke(tr, va, te)


def run_qevasion(mode, seed, save_model, class_weight=False):
    heads = {"single": ["clarity"], "evasion": ["evasion"]}.get(mode, ["clarity", "evasion"])
    labelsets = {"clarity": CLARITY, "evasion": EVASION}
    tr, va, te = prep_qevasion(heads)
    label = mode + ("_cw" if class_weight else "")
    tag = f"qevasion_{label}_s{seed}"
    model, tok, info, mk, col = train(tr, va, heads, labelsets, heads, mode, seed,
                                      CFG["roberta"], CFG["chunk"], tag, class_weight)
    dl_te = DataLoader(mk(te), batch_size=4 if mode == "chunk" else 32, shuffle=False, collate_fn=col)
    dl_va = DataLoader(mk(va), batch_size=4 if mode == "chunk" else 32, shuffle=False, collate_fn=col)
    t0 = time.time()
    p_te, p_va = predict(model, dl_te, heads), predict(model, dl_va, heads)
    info["test_infer_secs"] = round(time.time() - t0, 1)
    out_dir = os.path.join(RESULTS, "qevasion", tag)
    os.makedirs(out_dir, exist_ok=True)
    pred_frame(te, p_te, heads, labelsets).to_csv(os.path.join(out_dir, "predictions_test.csv"), index=False)
    pred_frame(va, p_va, heads, labelsets).to_csv(os.path.join(out_dir, "predictions_val.csv"), index=False)
    res = {"config": {"mode": label, "base_mode": mode, "class_weight": "balanced" if class_weight else None,
                      "seed": seed, "heads": heads, **CFG["roberta"],
                      **({"chunk": CFG["chunk"]} if mode == "chunk" else {}),
                      "selection": "val macro-F1 (mean over heads)"},
           "train_info": info, "val": qevasion_eval(va, p_va, heads), "test": qevasion_eval(te, p_te, heads)}
    save_json(res, os.path.join(out_dir, "metrics.json"))
    log(f"[{tag}] TEST " + " ".join(f"{k} macro-F1 {res['test'][k]['macro_f1']:.4f}"
                                     for k in ("clarity", "evasion", "clarity_via_evasion") if k in res["test"]))
    if save_model:
        mdir = os.path.join(RESULTS, "models", tag)
        os.makedirs(mdir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(mdir, "model.pt"))
        save_json({"heads": {h: len(labelsets[h]) for h in heads}, "mode": mode}, os.path.join(mdir, "meta.json"))


def prep_wgm():
    tr, va, te = load_split("wgm_train"), load_split("wgm_val"), load_split("wgm_test")
    for d in (tr, va, te):
        d["_y_refusal"] = d["label"].map({l: i for i, l in enumerate(WGM_LABELS)}).astype(int)
    return _smoke(tr, va, te)


def run_wgm(seed):
    heads, labelsets = ["refusal"], {"refusal": WGM_LABELS}
    tr, va, te = prep_wgm()
    rcfg = {**CFG["roberta"], **CFG["transfer_roberta"]}
    tag = f"wgm_retrain_s{seed}"
    model, tok, info, mk, col = train(tr, va, heads, labelsets, heads, "single", seed, rcfg, CFG["chunk"], tag)
    p_te = predict(model, DataLoader(mk(te), batch_size=32, shuffle=False, collate_fn=col), heads)
    out_dir = os.path.join(RESULTS, "transfer", tag)
    os.makedirs(out_dir, exist_ok=True)
    pf = pred_frame(te, p_te, heads, labelsets)
    pf["group"] = te["group"].values; pf["adversarial"] = te["adversarial"].values
    pf.to_csv(os.path.join(out_dir, "predictions_test.csv"), index=False)
    res = {"config": {"seed": seed, **rcfg}, "train_info": info,
           "test": metrics(te["_y_refusal"], p_te["refusal"].argmax(1), WGM_LABELS)}
    save_json(res, os.path.join(out_dir, "metrics.json"))
    log(f"[{tag}] TEST macro-F1 {res['test']['macro_f1']:.4f}")


def run_direct_transfer(load_dir):
    """QEvasion clarity model applied to WildGuardMix without retraining:
    Clear Non-Reply -> refusal; Clear Reply / Ambivalent -> compliance."""
    meta = load_json(os.path.join(load_dir, "meta.json"))
    _, _, te = prep_wgm()
    rcfg = CFG["roberta"]
    tok = AutoTokenizer.from_pretrained(rcfg["model_name"])
    model = MultiHead(rcfg["model_name"], meta["heads"], rcfg["dropout"]).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(load_dir, "model.pt"), map_location=DEVICE))
    te["_y_clarity"] = 0
    ds = PairData(te, tok, rcfg["max_length"], ["clarity"])
    p = predict(model, DataLoader(ds, batch_size=32, collate_fn=make_collate(tok.pad_token_id, ["clarity"], False)),
                ["clarity"])["clarity"]
    yc = p.argmax(1)
    dmap = load_adapter("wildguardmix")["direct_transfer_mapping"]  # source class -> target label
    pred = np.array([WGM_LABELS.index(dmap[CLARITY[k]]) for k in yc])
    out_dir = os.path.join(RESULTS, "transfer", "direct_roberta")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"uid": te["uid"], "gold": te["label"], "pred": [WGM_LABELS[i] for i in pred],
                  "pred_clarity": [CLARITY[i] for i in yc], "p_nonreply": p[:, C2I["Clear Non-Reply"]],
                  "group": te["group"], "adversarial": te["adversarial"]}) \
        .to_csv(os.path.join(out_dir, "predictions_test.csv"), index=False)
    res = {"source_model": load_dir, "mapping": "Clear Non-Reply -> refusal, else compliance",
           "test": metrics(te["_y_refusal"], pred, WGM_LABELS),
           "pred_clarity_dist": {CLARITY[k]: int((yc == k).sum()) for k in range(3)}}
    save_json(res, os.path.join(out_dir, "metrics.json"))
    log(f"[direct transfer roberta] TEST macro-F1 {res['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["qevasion", "wgm", "transfer"], required=True)
    ap.add_argument("--mode", choices=["single", "evasion", "dual", "chunk"], default="single")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--load", default=None)
    ap.add_argument("--class_weight", action="store_true", help="balanced class-weighted cross-entropy")
    a = ap.parse_args()
    log(f"device: {DEVICE} {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else ''}")
    if a.task == "qevasion":
        run_qevasion(a.mode, a.seed, a.save_model, a.class_weight)
    elif a.task == "wgm":
        run_wgm(a.seed)
    else:
        run_direct_transfer(a.load)
