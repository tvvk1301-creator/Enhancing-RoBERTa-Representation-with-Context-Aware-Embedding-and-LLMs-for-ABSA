"""Parsing, preprocessing and dataset classes.

Supported raw formats
  * semeval_xml : SemEval-2014 Task 4 (Laptop / Restaurant) and MAMS ATSA XML
  * twitter_tsv : Twitter-2015 as released with TomBERT (Yu & Jiang, 2019): tab-separated,
                  columns = index, label(0 neg/1 neu/2 pos), image_id, sentence with $T$, target
  * twitter_raw : Dong et al. (2014) 3-lines-per-sample format (sentence with $T$, target, -1/0/1)

Every example becomes a dict:
  id, text, aspect, start, end (char span of aspect in text), label (0 neg / 1 neu / 2 pos)
"""
import hashlib
import html
import json
import re
import xml.etree.ElementTree as ET

import torch
from torch.utils.data import Dataset

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_REPEAT = re.compile(r"(.)\1{2,}")


def _lower_keep_len(s):
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in s)


def clean_segment(s, lowercase=True):
    """Clean one text segment (done per segment so aspect offsets stay exact)."""
    s = html.unescape(s)
    s = _TAG.sub(" ", s)
    s = _REPEAT.sub(r"\1\1", s)          # soooo -> soo
    s = _WS.sub(" ", s)                  # irregular spacing
    if lowercase:
        s = _lower_keep_len(s)
    return s


def build_example(uid, text, start, end, label, lowercase=True, sent=None):
    pre = clean_segment(text[:start], lowercase)
    asp = clean_segment(text[start:end], lowercase).strip()
    suf = clean_segment(text[end:], lowercase)
    full = pre + asp + suf
    if sent is None:   # no sentence id in the source file (Twitter): group by identical text
        sent = "t" + hashlib.md5(full.encode("utf-8")).hexdigest()[:12]
    return {"id": uid, "sent": sent, "text": full, "aspect": asp, "start": len(pre),
            "end": len(pre) + len(asp), "label": label}


def read_semeval_xml(path, lowercase=True):
    root = ET.parse(path).getroot()
    out = []
    for n, sent in enumerate(root.iter("sentence")):
        sid = sent.get("id") or f"s{n}"        # MAMS files have no sentence id -> use the position
        text = sent.findtext("text")
        if text is None:
            continue
        terms = sent.find("aspectTerms")
        if terms is None:
            continue
        for t in terms.findall("aspectTerm"):
            pol = t.get("polarity")
            if pol not in LABEL2ID:       # drops "conflict" (and anything unknown)
                continue
            s, e = int(t.get("from")), int(t.get("to"))
            if t.get("term") == "NULL" or e <= s:   # implicit aspects have no span
                continue
            out.append(build_example(f"{sid}_{s}_{e}", text, s, e, LABEL2ID[pol], lowercase, sent=sid))
    return out


def _twitter_example(uid, sent, target, label, lowercase):
    idx = sent.find("$T$")
    if idx < 0:
        return None
    text = sent.replace("$T$", target, 1)
    return build_example(uid, text, idx, idx + len(target), label, lowercase)


def read_twitter_tsv(path, lowercase=True):
    out = []
    with open(path, encoding="utf-8") as f:
        next(f)  # header
        for n, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            _, lab, _, sent, target = parts[:5]
            ex = _twitter_example(f"tw_{n}", sent, target, int(lab), lowercase)
            if ex:
                out.append(ex)
    return out


def read_twitter_raw(path, lowercase=True):
    with open(path, encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    out = []
    for i in range(0, len(lines) - 2, 3):
        pol = int(lines[i + 2].strip()) + 1        # -1/0/1 -> 0/1/2
        ex = _twitter_example(f"tw_{i // 3}", lines[i].strip(), lines[i + 1].strip(), pol, lowercase)
        if ex:
            out.append(ex)
    return out


READERS = {"semeval_xml": read_semeval_xml, "twitter_tsv": read_twitter_tsv,
           "twitter_raw": read_twitter_raw}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class ABSADataset(Dataset):
    """Tokenises once; aspect mask = tokens whose char offsets overlap the aspect span."""

    def __init__(self, rows, tokenizer, max_len=192, llama_cache=None, llama_dim=3072):
        self.rows, self.llama_cache, self.llama_dim = rows, llama_cache, llama_dim
        self.items = []
        for r in rows:
            enc = tokenizer(r["text"], truncation=True, max_length=max_len,
                            return_offsets_mapping=True)
            mask = [1 if (o[1] > o[0] and o[0] < r["end"] and o[1] > r["start"]) else 0
                    for o in enc["offset_mapping"]]
            if sum(mask) == 0:                 # aspect truncated away -> fall back to first token
                mask[0] = 1
            self.items.append((enc["input_ids"], mask))
        self.pad_id = tokenizer.pad_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, am = self.items[i]
        item = {"input_ids": ids, "aspect_mask": am, "label": self.rows[i]["label"], "idx": i}
        if self.llama_cache is not None:
            item["llama"] = self.llama_cache[self.rows[i]["id"]]
        return item

    def collate(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        att = torch.zeros(len(batch), L, dtype=torch.long)
        asp = torch.zeros(len(batch), L, dtype=torch.long)
        for j, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[j, :n] = torch.tensor(b["input_ids"])
            att[j, :n] = 1
            asp[j, :n] = torch.tensor(b["aspect_mask"])
        out = {"input_ids": ids, "attention_mask": att, "aspect_mask": asp,
               "labels": torch.tensor([b["label"] for b in batch]),
               "idx": torch.tensor([b["idx"] for b in batch])}
        if self.llama_cache is not None:
            out["llama"] = torch.stack([b["llama"] for b in batch]).float()
        return out
