#!/bin/bash
#SBATCH --job-name=internal-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Mechanism check (p7_internal.py run).  OUT=out_internal SHARD=0 NSHARDS=4 sbatch slurm/internal_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_internal}; mkdir -p "$OUT"
$PY p7_internal.py run --out "$OUT/trace.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
