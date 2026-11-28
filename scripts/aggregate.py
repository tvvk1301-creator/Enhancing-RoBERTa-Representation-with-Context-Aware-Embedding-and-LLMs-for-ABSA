"""Aggregate metrics.json files across seeds into a mean +/- std table (markdown + csv).

  python scripts/aggregate.py --runs runs --tag full
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--tag", default="full")
ap.add_argument("--out", default="results_summary")
a = ap.parse_args()

agg = defaultdict(list)
for p in sorted(glob.glob(os.path.join(a.runs, "*", a.tag, "seed*", "metrics.json"))):
    m = json.load(open(p))
    agg[m["dataset"]].append((m["seed"], m["test"]["accuracy"] * 100, m["test"]["macro_f1"] * 100,
                              m["test"].get("weighted_f1", 0) * 100, m["test"].get("mcc", 0) * 100,
                              m["test"].get("cohen_kappa", 0) * 100))

lines = ["| Dataset | #seeds | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | MCC (x100) | Kappa (x100) |", "|---|---|---|---|---|---|---|"]
csv = ["dataset,n_seeds,acc_mean,acc_std,f1_mean,f1_std,wf1_mean,wf1_std,mcc_mean,mcc_std,kappa_mean,kappa_std"]
for ds, v in agg.items():
    cols = [np.array([x[i] for x in v]) for i in range(1, 6)]
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else 0.0
    lines.append(f"| {ds} | {len(v)} | " + " | ".join(f"{c.mean():.2f} ± {sd(c):.2f}" for c in cols) + " |")
    csv.append(f"{ds},{len(v)}," + ",".join(f"{c.mean():.4f},{sd(c):.4f}" for c in cols))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
open(a.out + ".md", "w").write("\n".join(lines) + "\n")
open(a.out + ".csv", "w").write("\n".join(csv) + "\n")
print("\n".join(lines))
