"""Paired significance tests between two configurations (e.g. full vs no_llama) on the test set.

For every seed present in both runs:
  * exact McNemar test on per-example correctness
  * sentence-clustered paired bootstrap of the macro-F1 difference (aspects of one sentence are resampled
    together, so correlated aspects do not inflate significance); two-sided p and 95% CI
Also reports mean/SD of the metrics over seeds with a t-based 95% CI. Apply a multiple-comparison
correction (e.g. Holm) yourself across datasets/comparisons and say so in the paper.

  python scripts/significance.py --dataset restaurant14 --a full --b no_llama --runs runs
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

LAB = {"negative": 0, "neutral": 1, "positive": 2}


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(cm.sum(1), 1)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return f.mean()


def cluster_counts(df, col):
    keys = {k: i for i, k in enumerate(df["text"].unique())}
    cl = df["text"].map(keys).values
    g = df["gold"].map(LAB).values
    p = df[col].map(LAB).values
    counts = np.zeros((len(keys), 9))
    np.add.at(counts, (cl, g * 3 + p), 1)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--a", required=True, help="tag of system A (e.g. full)")
    ap.add_argument("--b", required=True, help="tag of system B (comparator)")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for pa in sorted(glob.glob(os.path.join(a.runs, a.dataset, a.a, "seed*", "predictions_test.csv"))):
        seed = os.path.basename(os.path.dirname(pa))
        pb = os.path.join(a.runs, a.dataset, a.b, seed, "predictions_test.csv")
        if not os.path.exists(pb):
            continue
        A, B = pd.read_csv(pa), pd.read_csv(pb)
        assert (A["id"].values == B["id"].values).all(), "prediction files are not aligned"
        ca, cb = (A["pred"] == A["gold"]).values, (B["pred"] == B["gold"]).values
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())      # B right only / A right only
        mcn = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        CA, CB = cluster_counts(A, "pred"), cluster_counts(B, "pred")
        obs = macro_f1(CA.sum(0).reshape(3, 3)) - macro_f1(CB.sum(0).reshape(3, 3))
        k = len(CA)
        diffs = np.empty(a.boot)
        for i in range(a.boot):
            idx = rng.integers(0, k, k)
            diffs[i] = macro_f1(CA[idx].sum(0).reshape(3, 3)) - macro_f1(CB[idx].sum(0).reshape(3, 3))
        p_boot = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        rows.append({"seed": seed, "delta_macro_f1": obs, "ci95_low": np.percentile(diffs, 2.5),
                     "ci95_high": np.percentile(diffs, 97.5), "p_cluster_bootstrap": p_boot,
                     "mcnemar_A_only": n10, "mcnemar_B_only": n01, "p_mcnemar_exact": mcn})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    for tag in (a.a, a.b):
        ms = [json.load(open(p))["test"] for p in glob.glob(os.path.join(a.runs, a.dataset, tag, "seed*", "metrics.json"))]
        for key in ("accuracy", "macro_f1"):
            v = np.array([m[key] for m in ms]) * 100
            if len(v) > 1:
                h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                print(f"{tag:12s} {key:9s} {v.mean():.2f} ± {v.std(ddof=1):.2f} (95% CI ± {h:.2f}, n={len(v)})")
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
