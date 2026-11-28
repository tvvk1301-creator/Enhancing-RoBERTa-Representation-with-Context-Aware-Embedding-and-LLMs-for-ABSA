"""Extract frozen-LLaMA semantic vectors h_L once per example and cache them.

LLaMA is frozen, so h_L does not depend on training; caching removes the 3B model from the
training loop (fits a 16 GB T4). h_L = masked mean of the last hidden layer over the prompt tokens.

  python scripts/extract_llama.py --dataset restaurant14
Requires access to the gated model meta-llama/Llama-3.2-3B (`huggingface-cli login`).
"""
import argparse
import os
import sys

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from absa.data import read_jsonl            # noqa: E402
from absa.utils import load_config, set_seed  # noqa: E402

PROMPT = "Sentence: {text}\nAspect: {aspect}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    set_seed(cfg["seed"])
    lc = cfg["llama"]
    tok = AutoTokenizer.from_pretrained(lc["name"])
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    kw = {"torch_dtype": torch.float16, "device_map": "auto"}
    if lc["load_in_4bit"]:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModel.from_pretrained(lc["name"], **kw).eval()

    rows = []
    for s in ("train", "val", "test"):
        rows += read_jsonl(os.path.join(cfg["data"]["processed"], a.dataset, f"{s}.jsonl"))
    assert len({r["id"] for r in rows}) == len(rows), \
        "duplicate example ids: delete data/processed and rerun scripts/make_splits.py (ids must be unique)"
    cache = {}
    bs = lc["batch_size"]
    with torch.no_grad():
        for i in tqdm(range(0, len(rows), bs)):
            chunk = rows[i:i + bs]
            enc = tok([PROMPT.format(text=r["text"], aspect=r["aspect"]) for r in chunk],
                      return_tensors="pt", padding=True, truncation=True, max_length=lc["max_len"]).to(model.device)
            h = model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            for r, vec in zip(chunk, v.cpu().half()):
                cache[r["id"]] = vec
    os.makedirs(lc["cache_dir"], exist_ok=True)
    path = os.path.join(lc["cache_dir"], f"{a.dataset}_llama.pt")
    torch.save(cache, path)
    assert len(cache) == len(rows)
    print(f"saved {len(cache)} vectors (dim {v.size(-1)}) -> {path}")


if __name__ == "__main__":
    main()
