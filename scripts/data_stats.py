"""Regenerate Table 3 / Fig. 2 / Fig. 3 numbers and plots from the *processed split files*, so the manuscript's
dataset statistics are tied to the exact data used. Token lengths use the RoBERTa-large tokenizer.

  python scripts/data_stats.py --out stats
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from absa.data import LABELS, read_jsonl  # noqa: E402
from absa.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
ap.add_argument("--out", default="stats")
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
cfg = load_config(a.config, a.set)
tok = AutoTokenizer.from_pretrained(cfg["model"].get("tokenizer") or cfg["model"]["encoder"])
os.makedirs(a.out, exist_ok=True)
recs, lens = [], []
for ds in ("restaurant14", "laptop14", "mams", "twitter15"):
    for sp in ("train", "val", "test"):
        p = os.path.join(cfg["data"]["processed"], ds, f"{sp}.jsonl")
        if not os.path.exists(p):
            continue
        rows = read_jsonl(p)
        rec = {"dataset": ds, "split": sp, "n_aspects": len(rows), "n_sentences": len({r["text"] for r in rows})}
        rec.update({LABELS[k]: sum(r["label"] == k for r in rows) for k in range(3)})
        recs.append(rec)
        for r in rows:
            lens.append({"dataset": ds, "split": sp, "tokens": len(tok(r["text"])["input_ids"])})
df = pd.DataFrame(recs)
df.to_csv(os.path.join(a.out, "table3_counts.csv"), index=False)
print(df.to_string(index=False))
L = pd.DataFrame(lens)
L.groupby(["dataset", "split"])["tokens"].describe().to_csv(os.path.join(a.out, "length_stats.csv"))
fig, ax = plt.subplots(figsize=(6, 4))
tot = df.groupby("dataset")[LABELS].sum()
tot.plot(kind="bar", ax=ax); ax.set_ylabel("aspect instances (train+val+test)"); fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig2_polarity.png"), dpi=200)
fig, ax = plt.subplots(figsize=(6, 4))
for ds, g in L.groupby("dataset"):
    ax.hist(g["tokens"], bins=40, histtype="step", label=ds)
ax.set_xlabel("RoBERTa tokens"); ax.set_ylabel("frequency"); ax.legend(); fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig3_lengths.png"), dpi=200)
print("max tokens per dataset:\n", L.groupby("dataset")["tokens"].max())
