"""Fill the manuscript's ablation and additional-metrics tables from real run outputs.

Nothing is estimated or defaulted: a cell with no finished run is written as "—", and every cell that
is based on fewer than --seeds runs is listed in a warning so it cannot be mistaken for a 5-seed mean.

  python scripts/make_paper_tables.py --runs runs
Writes paper_tables.md (readable) and paper_tables.tex (LaTeX rows to paste).
"""
import argparse
import glob
import json
import os

import numpy as np

DATASETS = [("restaurant14", "Rest-14"), ("laptop14", "Laptop-14"), ("mams", "MAMS"), ("twitter15", "Twitter-15")]
VARIANTS = [("full", "Full model"), ("no_llama", "w/o LLaMA"), ("no_local", "w/o local proximity"),
            ("no_cross", "w/o cross-attention"), ("no_gate", "w/o gating (mean fuse)"),
            ("no_focal", "w/o focal loss (CE)"), ("roberta_only", "RoBERTa-large only"),
            ("simple_fusion", "Simple fusion (h_A + LLaMA)")]
WARN = []


def load(runs, ds, tag):
    out = []
    for p in sorted(glob.glob(os.path.join(runs, ds, tag, "seed*", "metrics.json"))):
        out.append(json.load(open(p))["test"])
    return out


def stat(rows, key, scale=100.0):
    v = np.array([r[key] for r in rows if key in r], dtype=float) * scale
    if len(v) == 0:
        return None
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0), len(v)


def cell(s, std=True, tex=False):
    if s is None:
        return "—"
    m, sd, _ = s
    pm = "$\\pm$" if tex else "±"
    return f"{m:.2f}{pm}{sd:.2f}" if std else f"{m:.2f}"


def check(name, n, expected):
    if n and n != expected:
        WARN.append(f"{name}: only {n} seed(s) finished (expected {expected})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds each cell should be based on")
    ap.add_argument("--mean-only", action="store_true", help="omit ± std in the cells")
    ap.add_argument("--out", default="paper_tables")
    a = ap.parse_args()
    std = not a.mean_only
    md, tex = [], []

    # ---------------- Table 6: ablation (Accuracy / macro-F1)
    md.append("### Ablation: Accuracy / macro-F1 (%), mean ± std over seeds\n")
    md.append("| Variant | " + " | ".join(n for _, n in DATASETS) + " |")
    md.append("|---|" + "---|" * len(DATASETS))
    tex.append("% Ablation table rows")
    for tag, name in VARIANTS:
        mc, tc = [], []
        for ds, dn in DATASETS:
            rows = load(a.runs, ds, tag)
            acc, f1 = stat(rows, "accuracy"), stat(rows, "macro_f1")
            if acc is None:
                mc.append("— / —"); tc.append("--- / ---")
            else:
                check(f"{tag}/{ds}", acc[2], a.seeds)
                mc.append(f"{cell(acc, std)} / {cell(f1, std)}")
                tc.append(f"{cell(acc, std, True)} / {cell(f1, std, True)}")
        md.append(f"| {name} | " + " | ".join(mc) + " |")
        tex.append(f"{name} & " + " & ".join(tc) + " \\\\")

    # ---------------- Table 10: additional metrics of the full model
    md.append("\n### Additional metrics of the full model (%), mean ± std over seeds\n")
    md.append("| Dataset | Weighted-F1 | MCC | Cohen's κ | Macro-P / Macro-R |")
    md.append("|---|---|---|---|---|")
    tex.append("\n% Additional metrics rows")
    for ds, dn in DATASETS:
        rows = load(a.runs, ds, "full")
        if not rows:
            md.append(f"| {dn} | — | — | — | — / — |"); tex.append(f"{dn} & --- & --- & --- & --- / --- \\\\")
            continue
        check(f"full/{ds}", len(rows), a.seeds)
        for r in rows:                                   # older metrics.json used the key "kappa"
            if "cohen_kappa" not in r and "kappa" in r:
                r["cohen_kappa"] = r["kappa"]
        wf, mcc, kap = stat(rows, "weighted_f1"), stat(rows, "mcc"), stat(rows, "cohen_kappa")
        p, r_ = stat(rows, "macro_precision"), stat(rows, "macro_recall")
        md.append(f"| {dn} | {cell(wf, std)} | {cell(mcc, std)} | {cell(kap, std)} | {cell(p, std)} / {cell(r_, std)} |")
        tex.append(f"{dn} & {cell(wf, std, True)} & {cell(mcc, std, True)} & {cell(kap, std, True)} & "
                   f"{cell(p, std, True)} / {cell(r_, std, True)} \\\\")

    if WARN:
        md.append("\n**Warnings (cells not based on the full number of seeds):**")
        md += [f"- {w}" for w in dict.fromkeys(WARN)]
    text = "\n".join(md)
    open(a.out + ".md", "w", encoding="utf-8").write(text + "\n")
    open(a.out + ".tex", "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print(text)
    print(f"\nwritten: {a.out}.md  {a.out}.tex")


if __name__ == "__main__":
    main()
