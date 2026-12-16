#!/bin/bash
#SBATCH --job-name=context-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Context-needed test (p5_context.py run).  SHARD=0 NSHARDS=4 sbatch slurm/context_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p5_context.py run --items out_context/items.jsonl --out out_context/results.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
