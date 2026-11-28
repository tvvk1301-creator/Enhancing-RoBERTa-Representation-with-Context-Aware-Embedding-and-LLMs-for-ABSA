"""Preprocess raw benchmark files and write deterministic split manifests.

Outputs
  data/processed/<dataset>/{train,val,test}.jsonl   cleaned examples (id, text, aspect, start, end, label)
  splits/<dataset>_split.json                        example IDs per split + SHA-256 of each jsonl

Test = the official test file. Validation = the official dev file when one exists (MAMS), otherwise
`val_fraction` of train drawn by whole sentences (aspects of a sentence never straddle splits) with `split_seed`. Re-running yields byte-identical files.

  python scripts/make_splits.py --dataset restaurant14
  python scripts/make_splits.py --all
"""
import argparse
import hashlib
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from absa.data import READERS, write_jsonl                      # noqa: E402
from absa.engine import dump_json                               # noqa: E402
from absa.utils import load_config                              # noqa: E402

# raw file locations (relative to data.root): (format, train, test, official dev file or None)
# If an official dev file exists (MAMS, Twitter-2015) it is used as validation; otherwise validation is
# carved from train, keeping all aspects of one sentence in the same split.
RAW = {
    "restaurant14": ("semeval_xml", "restaurant14/Restaurants_Train.xml", "restaurant14/Restaurants_Test_Gold.xml", None),
    "laptop14":     ("semeval_xml", "laptop14/Laptop_Train.xml",          "laptop14/Laptops_Test_Gold.xml",        None),
    "mams":         ("semeval_xml", "mams/train.xml",                     "mams/test.xml",                         "mams/val.xml"),
    "twitter15":    ("twitter_tsv", "twitter15/train.tsv",                "twitter15/test.tsv",                    "twitter15/dev.tsv"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def grouped_val(rows, frac, seed):
    """Sentence-grouped validation split: all aspects of a sentence stay together.
    Groups are bucketed by their majority label and sampled per bucket until each bucket has
    contributed ~frac of its examples, which keeps class proportions close to train."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["sent"]].append(r)
    buckets = defaultdict(list)
    for sid in sorted(groups):
        labs = [g["label"] for g in groups[sid]]
        buckets[max(sorted(set(labs)), key=labs.count)].append(sid)
    val_ids = set()
    for lab in sorted(buckets):
        sids = buckets[lab]
        rng.shuffle(sids)
        target = frac * sum(len(groups[x]) for x in sids)
        got = 0
        for sid in sids:
            if got >= target:
                break
            val_ids.update(g["id"] for g in groups[sid])
            got += len(groups[sid])
    return val_ids


def tag(rows, prefix):
    for r in rows:
        r["id"] = f"{prefix}:{r['id']}"
        if "sent" in r:
            r["sent"] = f"{prefix}:{r['sent']}"


def run(name, cfg):
    fmt, tr, te, dv = RAW[name]
    root = cfg["data"]["root"]
    for path in (tr, te, dv):
        if path and not os.path.isfile(os.path.join(root, path)):
            raise FileNotFoundError(
                f"Missing required {name} input file: {os.path.join(root, path)}"
            )
    reader = READERS[fmt]
    lc = cfg["data"]["lowercase"]
    train_all = reader(os.path.join(root, tr), lc)
    test = reader(os.path.join(root, te), lc)
    # Raw ids repeat between the train/dev/test files (e.g. Twitter "tw_0", MAMS sentence numbers), but the LLaMA
    # feature cache is keyed by id, so ids must be unique across ALL splits. Prefix each file's ids.
    tag(train_all, "tr")
    tag(test, "te")
    # de-duplicate ids defensively (same sentence/aspect span appearing twice)
    seen, uniq = set(), []
    for r in train_all:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    if len(uniq) != len(train_all):
        print(f"WARNING: {len(train_all) - len(uniq)} duplicate train examples (same id) were dropped")
    train_all = uniq
    dev_path = os.path.join(root, dv) if dv else None
    if dev_path and os.path.exists(dev_path):
        dev = reader(dev_path, lc)
        tag(dev, "va")
        splits = {"train": train_all, "val": dev, "test": test}
        source = "official dev file"
    else:
        val_ids = grouped_val(train_all, cfg["val_fraction"], cfg["split_seed"])
        splits = {"train": [r for r in train_all if r["id"] not in val_ids],
                  "val": [r for r in train_all if r["id"] in val_ids],
                  "test": test}
        source = "sentence-grouped carve-out of train"
    # hard guarantee for the split WE create: no train sentence is also in the carved-out validation set.
    # (Sentence ids are only unique within one raw file, so train/test are not compared by id.)
    if source != "official dev file":
        tr_s = {r["sent"] for r in splits["train"]}
        assert not any(r["sent"] in tr_s for r in splits["val"]), "sentence leaks between train and val"
    all_ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(all_ids) == len(set(all_ids)), "example ids must be unique across train/val/test"
    test_texts = {r["text"] for r in splits["test"]}
    overlap = sum(r["text"] in test_texts for r in splits["train"])
    out = os.path.join(cfg["data"]["processed"], name)
    os.makedirs(out, exist_ok=True)
    manifest = {"dataset": name, "val_source": source, "split_seed": cfg["split_seed"],
                "val_fraction": cfg["val_fraction"],
                "lowercase": lc, "train_test_identical_text_rows": overlap, "splits": {}}
    for s, rows in splits.items():
        p = os.path.join(out, f"{s}.jsonl")
        write_jsonl(p, rows)
        cnt = [sum(r["label"] == k for r in rows) for k in range(3)]
        manifest["splits"][s] = {"n": len(rows), "negative": cnt[0], "neutral": cnt[1], "positive": cnt[2],
                                 "sha256": sha256(p), "ids": [r["id"] for r in rows]}
        print(f"{name:13s} {s:5s} n={len(rows):5d} neg/neu/pos={cnt}")
    dump_json(os.path.join(cfg["data"]["splits"], f"{name}_split.json"), manifest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml"])
    ap.add_argument("--dataset", choices=list(RAW))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    for n in (RAW if a.all else [a.dataset]):
        run(n, cfg)
