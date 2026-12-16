#!/bin/bash
#SBATCH --job-name=scale-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Attention-scaling effects (p10_scale.py).  STEP=check|run  OUT=out_scale SHARD=0 NSHARDS=6 sbatch slurm/scale_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_scale}; mkdir -p "$OUT"
if [ "${STEP:-run}" = check ]; then
  $PY p10_scale.py check --limit 4
else
  $PY p10_scale.py run --out "$OUT/scale.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
fi
