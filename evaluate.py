"""Re-evaluate a saved checkpoint on a split and (re)write metrics + predictions.

  python evaluate.py --dataset restaurant14 --checkpoint runs/restaurant14/full/seed42/best.pt --split test
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from absa.data import ABSADataset, read_jsonl
from absa.engine import dump_json, evaluate_split
from absa.model import HybridABSA
from absa.utils import get_logger, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    log = get_logger("eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer") or cfg["model"]["encoder"])
    rows = read_jsonl(os.path.join(cfg["data"]["processed"], a.dataset, f"{a.split}.jsonl"))
    cache = torch.load(os.path.join(cfg["llama"]["cache_dir"], f"{a.dataset}_llama.pt")) \
        if cfg["model"]["use_llama"] else None
    ds = ABSADataset(rows, tok, cfg["data"]["max_len"], cache, cfg["llama"]["dim"])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], collate_fn=ds.collate)
    model = HybridABSA(cfg).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device))
    out = a.out or os.path.dirname(a.checkpoint)
    m = evaluate_split(model, loader, rows, device, cfg["train"]["fp16"],
                       os.path.join(out, f"predictions_{a.split}_reeval.csv"))
    dump_json(os.path.join(out, f"metrics_{a.split}_reeval.json"), m)
    log.info(f"{a.dataset}/{a.split}: acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
