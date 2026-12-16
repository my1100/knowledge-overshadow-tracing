#!/bin/bash
#SBATCH --job-name=rem-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# removal decode on M3-SQ flagged prompts (p16_removal.py).  SHARD=0 NSHARDS=2 sbatch slurm/removal_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p16_removal.py run --records out_m3sq/results.jsonl --items out_m3sq/items.jsonl --out out_m3sq/removal.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
