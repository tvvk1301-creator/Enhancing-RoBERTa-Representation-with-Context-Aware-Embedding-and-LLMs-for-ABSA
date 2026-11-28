"""CPU smoke test: synthetic SemEval XML -> splits -> tiny model -> train 1 epoch -> evaluate.
Verifies the plumbing (parsing, offsets, masks, model forward/backward, metrics, outputs).
It does NOT reproduce paper numbers (random tiny encoder, synthetic data).

  python tests/smoke_test.py
"""
import json
import os
import random
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "_smoke")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(os.path.join(TMP, "raw/restaurant14"))

rng = random.Random(0)
POS = ["delicious", "great", "amazing"]
NEG = ["slow", "awful", "bland"]
NEU = ["okay", "average", "standard"]
ASP = ["pasta", "service", "pizza", "waiter"]


def make(n, path):
    s = ['<sentences>']
    for i in range(n):
        a = rng.choice(ASP)
        lab, w = rng.choice([("positive", POS), ("negative", NEG), ("neutral", NEU)])
        text = f"The {a} was {rng.choice(w)} today!!"
        f = text.index(a)
        s.append(f'<sentence id="{i}"><text>{text}</text><aspectTerms>'
                 f'<aspectTerm term="{a}" polarity="{lab}" from="{f}" to="{f + len(a)}"/>'
                 f'</aspectTerms></sentence>')
    s.append("</sentences>")
    open(path, "w").write("\n".join(s))


make(80, os.path.join(TMP, "raw/restaurant14/Restaurants_Train.xml"))
make(30, os.path.join(TMP, "raw/restaurant14/Restaurants_Test_Gold.xml"))
ov = [f"data.root={TMP}/raw", f"data.processed={TMP}/processed", f"data.splits={TMP}/splits",
      "model.tiny=true", "model.use_llama=true", "llama.dim=16", f"llama.cache_dir={TMP}/cache",
      "train.epochs=2", "train.batch_size=8", "train.fp16=false", "train.num_workers=0",
      f"output.dir={TMP}/runs"]


# offline word-level tokenizer (the real run uses the roberta-large BPE tokenizer from the HF Hub)
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402
_vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<s>", "</s>", "the", "was", "today", "!", *ASP, *POS, *NEG, *NEU])}
_tk = Tokenizer(models.WordLevel(_vocab, unk_token="<unk>"))
_tk.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object=_tk, pad_token="<pad>", unk_token="<unk>").save_pretrained(f"{TMP}/tok")
ov.append(f"model.tokenizer={TMP}/tok")


def run(cmd):
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


run([sys.executable, "scripts/make_splits.py", "--dataset", "restaurant14", "--set", *ov])
# fake LLaMA cache (real one comes from scripts/extract_llama.py)
import torch  # noqa: E402
sys.path.insert(0, ROOT)
from absa.data import read_jsonl  # noqa: E402
cache = {}
for s in ("train", "val", "test"):
    for r in read_jsonl(f"{TMP}/processed/restaurant14/{s}.jsonl"):
        cache[r["id"]] = torch.randn(16).half()
os.makedirs(f"{TMP}/cache")
torch.save(cache, f"{TMP}/cache/restaurant14_llama.pt")

# offsets sanity: aspect span must slice back to the aspect string
for r in read_jsonl(f"{TMP}/processed/restaurant14/train.jsonl"):
    assert r["text"][r["start"]:r["end"]] == r["aspect"], r

run([sys.executable, "train.py", "--dataset", "restaurant14", "--seed", "1", "--set", *ov])
m = json.load(open(f"{TMP}/runs/restaurant14/full/seed1/metrics.json"))
assert 0.0 <= m["test"]["macro_f1"] <= 1.0
ck = f"{TMP}/runs/restaurant14/full/seed1/best.pt"
run([sys.executable, "evaluate.py", "--dataset", "restaurant14", "--checkpoint", ck, "--set", *ov])
run([sys.executable, "scripts/aggregate.py", "--runs", f"{TMP}/runs", "--out", f"{TMP}/summary"])
print("SMOKE TEST PASSED")
