#!/usr/bin/env bash
# Full pipeline: preprocess -> extract LLaMA vectors -> train/evaluate 5 seeds x 4 datasets -> aggregate.
# Expected raw data layout: see README.md ("Data").
set -euo pipefail
DATASETS=(restaurant14 laptop14 mams twitter15)
SEEDS=(42 43 44 45 46)

python scripts/make_splits.py --all
for ds in "${DATASETS[@]}"; do
  python scripts/extract_llama.py --dataset "$ds"
  for seed in "${SEEDS[@]}"; do
    python train.py --dataset "$ds" --seed "$seed" --tag full
  done
done
python scripts/aggregate.py --runs runs --tag full

# Ablations from Sec. 5.1 (run on one dataset; extend as needed)
# python train.py --dataset restaurant14 --seed 42 --tag no_llama  --set model.use_llama=false
# python train.py --dataset restaurant14 --seed 42 --tag no_focal  --set train.loss=ce
# python train.py --dataset restaurant14 --seed 42 --tag no_cross  --set model.use_cross=false
# python train.py --dataset restaurant14 --seed 42 --tag no_local  --set model.use_local=false
# python train.py --dataset restaurant14 --seed 42 --tag no_self   --set model.use_self_attn=false
# python train.py --dataset restaurant14 --seed 42 --tag no_gate --set model.use_gate=false
