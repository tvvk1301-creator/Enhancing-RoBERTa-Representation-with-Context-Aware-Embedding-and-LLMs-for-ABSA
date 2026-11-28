"""Class-wise metrics, confusion matrix, and robustness subsets from a predictions_test.csv.

Subsets (computed from the data itself, no extra annotation):
  multi_conflict : sentences with >=2 aspects whose gold polarities differ
  negation       : sentences containing a negation cue (regex list below)
Sarcasm is not annotated in these benchmarks, so it cannot be evaluated here; do not claim it.

  python scripts/analyze_predictions.py runs/mams/full/seed42/predictions_test.csv
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

NEG = re.compile(r"\b(not|no|never|nothing|none|neither|nor|without|hardly|barely|cannot)\b|n't")
L = ["negative", "neutral", "positive"]


def summarize(df):
    if len(df) == 0:
        return {"n": 0}
    return {"n": int(len(df)), "accuracy": float(accuracy_score(df.gold, df.pred)),
            "macro_f1": float(f1_score(df.gold, df.pred, labels=L, average="macro", zero_division=0))}


df = pd.read_csv(sys.argv[1])
out = {"overall": summarize(df),
       "confusion_matrix_rows_gold_cols_pred": confusion_matrix(df.gold, df.pred, labels=L).tolist(),
       "confusion_matrix_row_normalised": np.round(
           confusion_matrix(df.gold, df.pred, labels=L, normalize="true"), 4).tolist()}
g = df.groupby("text")["gold"].agg(["count", "nunique"])
conflict = g[(g["count"] >= 2) & (g["nunique"] >= 2)].index
out["multi_conflict"] = summarize(df[df.text.isin(conflict)])
out["negation"] = summarize(df[df.text.apply(lambda t: bool(NEG.search(str(t))))])
print(json.dumps(out, indent=2))
