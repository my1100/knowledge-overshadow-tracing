#!/bin/bash
#SBATCH --job-name=ground-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Grounding-gate test (p6_grounding.py run).  OUT=out_ground SHARD=0 NSHARDS=4 sbatch slurm/ground_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_ground}; mkdir -p "$OUT"
$PY p6_grounding.py run --items out_ground/items.jsonl --out "$OUT/results.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
if [ -n "${REPORT:-}" ]; then $PY p6_grounding.py report --results "$OUT/results.jsonl" --out "$OUT/report.md"; fi
