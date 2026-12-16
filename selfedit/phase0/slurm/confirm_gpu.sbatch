#!/bin/bash
#SBATCH --job-name=confirm-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Confirmatory test (p4_confirm.py) on Qwen3.5-27B.  Submit from selfedit/phase0:
#   OUT=out_confirm SHARD=0 NSHARDS=4 sbatch slurm/confirm_gpu.sbatch
#   STEP=smoke OUT=out_confirm_smoke ARGS="--n 6" sbatch slurm/confirm_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_confirm}; mkdir -p "$OUT" logs
$PY p4_confirm.py run --out "$OUT/results.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
if [ "${STEP:-run}" = smoke ]; then
  $PY p4_confirm.py report --results "$OUT/results.jsonl" --out "$OUT/report.md"
fi
