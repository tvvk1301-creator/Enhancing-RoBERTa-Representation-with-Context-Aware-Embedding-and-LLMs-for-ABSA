"""Evaluation and training loop shared by train.py / evaluate.py."""
import csv
import json
import os

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support)

from .data import LABELS
from .model import FocalLoss


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, loader, device, fp16=False):
    model.eval()
    probs, golds, idxs, gates = [], [], [], []
    for batch in loader:
        b = move(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(**b)
        probs.append(torch.softmax(logits.float(), -1).cpu())
        golds.append(b["labels"].cpu())
        idxs.append(b["idx"].cpu())
        if getattr(model, "last_gate", None) is not None:
            gates.append(model.last_gate.float().cpu())
    g = torch.cat(gates).numpy() if gates else None
    return torch.cat(probs).numpy(), torch.cat(golds).numpy(), torch.cat(idxs).numpy(), g


def compute_metrics(gold, pred):
    p, r, f, _ = precision_recall_fscore_support(gold, pred, average="macro", zero_division=0)
    pc = precision_recall_fscore_support(gold, pred, labels=[0, 1, 2], zero_division=0)
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f), "macro_precision": float(p), "macro_recall": float(r),
        "weighted_f1": float(f1_score(gold, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(gold, pred)), "kappa": float(cohen_kappa_score(gold, pred)),
        "weighted_f1": float(f1_score(gold, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(gold, pred)),
        "cohen_kappa": float(cohen_kappa_score(gold, pred)),
        "per_class": {LABELS[i]: {"precision": float(pc[0][i]), "recall": float(pc[1][i]),
                                  "f1": float(pc[2][i]), "support": int(pc[3][i])} for i in range(3)},
        "confusion_matrix": confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
    }


def save_predictions(path, rows, probs, idxs, gates=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "sent", "aspect", "text", "gold", "pred", "p_negative", "p_neutral", "p_positive"])
        for p, i in zip(probs, idxs):
            r = rows[i]
            w.writerow([r["id"], r.get("sent", r["id"]), r["aspect"], r["text"], LABELS[r["label"]],
                        LABELS[int(p.argmax())], *[f"{x:.6f}" for x in p]])


def evaluate_split(model, loader, rows, device, fp16, pred_path=None):
    probs, gold, idxs, gates = predict(model, loader, device, fp16)
    m = compute_metrics(gold, probs.argmax(1))
    if gates is not None:
        m["mean_gate"] = {"local": float(gates[:, 0].mean()), "global": float(gates[:, 1].mean()),
                          "cross": float(gates[:, 2].mean())}
    if pred_path:
        save_predictions(pred_path, rows, probs, idxs, gates)
    return m


def class_alpha(rows, mode):
    if mode != "balanced":
        return None
    counts = np.bincount([r["label"] for r in rows], minlength=3).astype(float)
    w = counts.sum() / (3 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float)


def make_loss(cfg, train_rows, device):
    tc = cfg["train"]
    if tc["loss"] == "focal":
        return FocalLoss(tc["focal_gamma"], class_alpha(train_rows, tc.get("focal_alpha"))).to(device)
    return torch.nn.CrossEntropyLoss().to(device)


def dump_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
