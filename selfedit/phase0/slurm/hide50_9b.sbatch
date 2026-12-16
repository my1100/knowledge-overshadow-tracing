#!/bin/bash
#SBATCH --job-name=hide50-9b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
# The 50 cases diagnostic (p34_hide.py).  LIMIT=3 sbatch slurm/hide50_9b.sbatch  (smoke) ; sbatch slurm/hide50_9b.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p34_hide.py run --model allenai/Olmo-3-7B-Instruct --out "${OUT:-out_hide50/results.jsonl}.shard${SHARD:-0}" --limit "${LIMIT:-0}" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
