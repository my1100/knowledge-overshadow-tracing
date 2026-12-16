#!/bin/bash
#SBATCH --job-name=guard
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=03:00:00
# Experiment 1, bare-answer guard and same-runner deletion (PREREG_M3SQ.md, 2026-12-06): signals and decodes; the GPU
# runs forward passes only; arms are scored afterwards on CPU (posthoc/guard_eval.py).
# CMD=check ITEMS=... sbatch --time=00:40:00 ... ; ITEMS=... OUTD=... SPLIT=... SHARD=i NSHARDS=n sbatch ... (resumable)
# Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
ITEMS=${ITEMS:-out_eqset/selected.jsonl}
if [ "${CMD:-run}" = check ]; then
  $PY p44_guard.py check --items "$ITEMS"
else
  $PY p44_guard.py run --items "$ITEMS" --out "${OUTD:-out_guard}" --split "${SPLIT:-}" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
