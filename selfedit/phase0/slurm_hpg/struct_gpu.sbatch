#!/bin/bash
#SBATCH --job-name=struct
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
# Experiment 2, structured licence (PREREG_M3SQ.md, 2026-12-06). CMD=check|run; ITEMS, SPLIT, TAG, SHARD, NSHARDS. Submit from selfedit/phase0.
if [ "${CMD:-run}" = check ]; then
  $PY p46_struct.py check --items "${ITEMS:-out_oset/selected.jsonl}" --split "${SPLIT:-dev}"
else
  $PY p46_struct.py run --items "${ITEMS:-out_oset/selected.jsonl}" --split "${SPLIT:-dev}" --tag "${TAG:-oset}" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
