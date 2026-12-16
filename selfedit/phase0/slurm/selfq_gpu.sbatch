#!/bin/bash
#SBATCH --job-name=selfq-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# subject by self-query (p15_selfq.py run).  SHARD=0 NSHARDS=4 sbatch slurm/selfq_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p15_selfq.py run --out out_selfq/selfq.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
