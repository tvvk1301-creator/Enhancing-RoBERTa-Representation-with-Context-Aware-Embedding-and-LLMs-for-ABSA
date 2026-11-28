# RoBERTa-large and Frozen LLaMA for Aspect-Based Sentiment Analysis

Reference implementation for *Enhancing RoBERTa Representation with Context-Aware Embedding and LLMs for Aspect-Based Sentiment Analysis*. The code supports preprocessing, deterministic split generation, model training and evaluation, prediction analysis, and statistical comparisons for Restaurant-14, Laptop-14, MAMS, and Twitter-15.

## Repository contents

- `absa/`: dataset, model, training, and evaluation utilities
- `configs/default.yaml`: model and training configuration
- `scripts/`: preprocessing, training orchestration, metrics, and analysis scripts
- `splits/`: split manifests and checksums for the prepared data
- `tests/smoke_test.py`: a small CPU test using synthetic data
- `train.py` and `evaluate.py`: training and evaluation entry points

Raw and processed dataset files are included in `data/`. The source corpora are subject to their respective terms and attribution requirements; review those terms before redistributing this repository. Model caches, logs, checkpoints, and prediction outputs are not included.

## Requirements

- Python 3.10 or later
- Packages listed in `requirements.txt`
- A Hugging Face account with access to `meta-llama/Llama-3.2-3B` for LLaMA feature extraction
- A supported CUDA/Linux environment for 4-bit LLaMA extraction

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Authenticate with Hugging Face before downloading the gated LLaMA checkpoint:

```bash
huggingface-cli login
```

## Data preparation

The included raw files are under `data/raw/`:

```text
data/raw/restaurant14/Restaurants_Train.xml
data/raw/restaurant14/Restaurants_Test_Gold.xml
data/raw/laptop14/Laptop_Train.xml
data/raw/laptop14/Laptops_Test_Gold.xml
data/raw/mams/train.xml
data/raw/mams/val.xml
data/raw/mams/test.xml
data/raw/twitter_raw_standin/train.raw
data/raw/twitter_raw_standin/test.raw
```

The included Twitter `.raw` files are an ACL-14 short-data stand-in, not the official Twitter-15 dataset. Their processed examples and manifest are named `twitter_raw_standin` to avoid confusing them with the paper's Twitter-15 results. To reproduce Twitter-15 experiments, obtain the official TomBERT-format files and place `train.tsv`, `dev.tsv`, and `test.tsv` in `data/raw/twitter15/`.

File paths and supported input formats are defined in `scripts/make_splits.py`. Generate the processed data and split manifests for all four paper datasets only after placing the official Twitter-15 files at the path above:

```bash
python scripts/make_splits.py --all
```

The script writes processed examples under `data/processed/` and updates the manifests in `splits/`. It keeps all aspects from a sentence in the same split when creating a validation split from training data. The test data is reserved for final evaluation.

## Training and evaluation

Run the CPU plumbing test with synthetic data:

```bash
python tests/smoke_test.py
```

For a full experiment, the platform-specific orchestration scripts preprocess the data, extract LLaMA features, train the configured dataset/seed combinations, and aggregate results:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

```bash
bash scripts/run_all.sh
```

To run a single dataset and seed:

```bash
python scripts/extract_llama.py --dataset restaurant14
python train.py --dataset restaurant14 --seed 42
python evaluate.py --dataset restaurant14 --checkpoint runs/restaurant14/full/seed42/best.pt
```

Training outputs are written to `runs/`; cached LLaMA features are written to `cache/`. These generated files are excluded from version control.

## Analysis utilities

The scripts include data statistics, prediction analysis, paired significance tests, ablations, and result aggregation. Run a script with `--help` to see its supported options. Analysis requiring model predictions or raw data must be run after preparing the corresponding files.

The checked-in split manifests are carried over from the working project. Their counts and source checksums have not yet been reconciled with the manuscript's dataset-statistics table; in particular, the `twitter_raw_standin` manifest is not a Twitter-15 manifest. Verify or regenerate the manifests against the exact official source files before publication.

## Before public release

Review the manuscript's dataset counts and reported metrics against the included split manifests and the outputs generated from the released code. Add the repository URL to the manuscript after publishing this code. Choose and add a licence that is appropriate for the code before making the repository public.
