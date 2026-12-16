#!/bin/bash
#SBATCH --job-name=base-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# SQ-rewrite text baseline (p17_baseline.py).  ITEMS=out_confirm2/items.jsonl OUT=out_confirm2/baseline.jsonl SHARD=0 NSHARDS=4 sbatch slurm/baseline_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p17_baseline.py run --items "$ITEMS" --out "$OUT" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
