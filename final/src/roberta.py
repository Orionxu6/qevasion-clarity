"""Encoders, tokenization and inference. See study.engine for all training and selection."""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel
from .common import pretrained
from .common import C2I, E2I, WGM_LABELS, ROOT, load_json
from .data import load_split

CFG = load_json(os.path.join(ROOT, "configs", "default.json"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------------------------------------------------------------------- data
class PairData(Dataset):
    """Standard pair encoding: <s> question </s></s> answer </s>, longest_first truncation."""

    def __init__(self, df, tok, max_len, heads):
        self.enc = tok(df["text_a"].tolist(), df["text_b"].tolist(), truncation="longest_first",
                       max_length=max_len)
        self.labels = {h: df[f"_y_{h}"].tolist() for h in heads}
        # Exact pre-truncation lengths are computed independently by study.metadata.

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
        self.encoder = pretrained(AutoModel, name)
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


def pred_frame(df, probs, heads, labelsets):
    out = pd.DataFrame({"uid": df["uid"]})
    for h in heads:
        labs = labelsets[h]
        out[f"gold_{h}"] = [labs[i] if i >= 0 else None for i in df[f"_y_{h}"]]
        out[f"pred_{h}"] = [labs[i] for i in probs[h].argmax(1)]
        for j, lab in enumerate(labs):
            out[f"p_{h}_{lab}"] = probs[h][:, j]
    return out


def prep_qevasion(heads):
    tr, va, te = load_split("qevasion_train"), load_split("qevasion_val"), load_split("qevasion_test")
    for d in (tr, va, te):
        d["_y_clarity"] = d["clarity_gold"].map(C2I).astype(int)
        d["_y_evasion"] = d["evasion_gold"].map(E2I).fillna(-100).astype(int)
    return tr, va, te


def prep_wgm():
    tr, va, te = load_split("wgm_train"), load_split("wgm_val"), load_split("wgm_test")
    for d in (tr, va, te):
        d["_y_refusal"] = d["label"].map({l: i for i, l in enumerate(WGM_LABELS)}).astype(int)
    return tr, va, te
