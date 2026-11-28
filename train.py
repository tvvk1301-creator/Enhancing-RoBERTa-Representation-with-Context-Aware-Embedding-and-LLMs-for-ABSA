"""Train one (dataset, seed). Checkpoint selection uses validation macro-F1 only;
the test set is evaluated once, with the selected checkpoint.

  python train.py --dataset restaurant14 --seed 42
  python train.py --dataset laptop14 --seed 42 --set model.use_llama=false   # ablation
"""
import argparse
import csv
import math
import os
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from absa.data import ABSADataset, read_jsonl
from absa.engine import dump_json, evaluate_split, make_loss, move
from absa.model import HybridABSA
from absa.utils import get_logger, load_config, set_seed


def build_loaders(cfg, dataset, tok):
    proc = os.path.join(cfg["data"]["processed"], dataset)
    rows = {s: read_jsonl(os.path.join(proc, f"{s}.jsonl")) for s in ("train", "val", "test")}
    cache = None
    if cfg["model"]["use_llama"]:
        path = os.path.join(cfg["llama"]["cache_dir"], f"{dataset}_llama.pt")
        cache = torch.load(path)
        missing = sum(r["id"] not in cache for s in rows.values() for r in s)
        if missing:
            raise RuntimeError(f"LLaMA cache {path} is out of date ({missing} examples missing). "
                               f"Delete it and run: python scripts/extract_llama.py --dataset {dataset}")
    sets = {s: ABSADataset(rows[s], tok, cfg["data"]["max_len"], cache, cfg["llama"]["dim"]) for s in rows}
    tc = cfg["train"]
    loaders = {s: DataLoader(sets[s], batch_size=tc["batch_size"], shuffle=(s == "train"),
                             collate_fn=sets[s].collate, num_workers=tc["num_workers"],
                             drop_last=False) for s in sets}
    return rows, loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--dataset", required=True, choices=["restaurant14", "laptop14", "mams", "twitter15"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tag", default="full", help="run name, e.g. an ablation label")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=1")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)
    out = os.path.join(cfg["output"]["dir"], args.dataset, args.tag, f"seed{seed}")
    log = get_logger("train", os.path.join(out, "train.log"))
    dump_json(os.path.join(out, "config_resolved.json"), {**cfg, "run_seed": seed, "dataset": args.dataset})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"dataset={args.dataset} tag={args.tag} seed={seed} device={device}")

    tok = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer") or cfg["model"]["encoder"])
    rows, loaders = build_loaders(cfg, args.dataset, tok)
    model = HybridABSA(cfg).to(device)
    tc = cfg["train"]

    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": tc["lr"]},
                             {"params": head_params, "lr": tc["head_lr"]}], weight_decay=tc["weight_decay"])
    steps = tc["epochs"] * math.ceil(len(loaders["train"].dataset) / tc["batch_size"])
    sched = get_cosine_schedule_with_warmup(opt, int(tc["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=tc["fp16"] and device.type == "cuda")
    loss_fn = make_loss(cfg, rows["train"], device)

    best, best_path = -1.0, os.path.join(out, "best.pt")
    hist_path = os.path.join(out, "history.csv")
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_accuracy", "val_macro_f1", "seconds"])

    for ep in range(1, tc["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for batch in loaders["train"]:
            b = move(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=tc["fp16"] and device.type == "cuda"):
                logits = model(**b)
            loss = loss_fn(logits, b["labels"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b["labels"])
            n += len(b["labels"])
        vm = evaluate_split(model, loaders["val"], rows["val"], device, tc["fp16"])
        log.info(f"epoch {ep:02d} loss {tot / n:.4f} val_acc {vm['accuracy']:.4f} "
                 f"val_macro_f1 {vm['macro_f1']:.4f} ({time.time() - t0:.0f}s)")
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, f"{tot / n:.6f}", f"{vm['accuracy']:.6f}",
                                    f"{vm['macro_f1']:.6f}", f"{time.time() - t0:.1f}"])
        if vm["macro_f1"] > best:
            best = vm["macro_f1"]
            torch.save(model.state_dict(), best_path)
            log.info(f"  new best val macro-F1 {best:.4f} -> saved")

    model.load_state_dict(torch.load(best_path, map_location=device))
    res = {"dataset": args.dataset, "tag": args.tag, "seed": seed, "best_val_macro_f1": best}
    res["val"] = evaluate_split(model, loaders["val"], rows["val"], device, tc["fp16"],
                                os.path.join(out, "predictions_val.csv"))
    res["test"] = evaluate_split(model, loaders["test"], rows["test"], device, tc["fp16"],
                                 os.path.join(out, "predictions_test.csv"))
    dump_json(os.path.join(out, "metrics.json"), res)
    log.info(f"TEST acc {res['test']['accuracy']:.4f} macro-F1 {res['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
