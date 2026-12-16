#!/bin/bash
#SBATCH --job-name=licmask
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=06:00:00
# Per-entity licence mask, signals (PREREG_M3SQ.md "New OLMo set and the per-entity licence mask"). GPU busy with forward
# passes only; arms are scored afterwards on CPU (licmask_report.sbatch).
# CMD=check sbatch --time=00:40:00 ... ; SHARD=i NSHARDS=n sbatch ... (resumable).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if [ "${CMD:-run}" = check ]; then
  $PY p41_licmask.py check --items "${ITEMS:-out_oset/selected.jsonl}"
else
  $PY p41_licmask.py run --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
