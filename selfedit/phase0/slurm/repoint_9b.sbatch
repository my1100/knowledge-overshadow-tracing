#!/bin/bash
#SBATCH --job-name=repoint-9b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
# Re-pointing / subject boost Stage 1 (p35_repoint.py).  CMD=check sbatch ... ; SHARD=i NSHARDS=n sbatch ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${CMD:-run}" = check ]; then
  $PY p35_repoint.py check
else
  $PY p35_repoint.py run --out out_repoint/results.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
