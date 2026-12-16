#!/bin/bash
#SBATCH --job-name=m3-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# M3 development run (p11_m3.py run; dev sets only).  OUT=out_m3 SET=dev SHARD=0 NSHARDS=3 sbatch slurm/m3_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_m3}; mkdir -p "$OUT"
$PY p11_m3.py run --out "$OUT/${SET:-dev}.jsonl" --set "${SET:-dev}" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
