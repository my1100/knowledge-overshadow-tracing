#!/bin/bash
#SBATCH --job-name=m4g2
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# M4-fixed generic port (p22_m4_generic.py).  STEP=check|run MODEL=... ITEMS=... OUT=... SHARD=0 NSHARDS=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${STEP:-run}" = check ]; then $PY p22_m4_generic.py check --model "$MODEL"; else
$PY p22_m4_generic.py run --model "$MODEL" --items "$ITEMS" --out "$OUT/results.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"; fi
