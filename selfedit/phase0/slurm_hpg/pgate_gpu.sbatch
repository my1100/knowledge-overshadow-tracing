#!/bin/bash
#SBATCH --job-name=pgate
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=04:00:00
# Direction 2 (PREREG_M3SQ.md, 2026-12-08): reading pass + probe gate + decodes where the gate differs from UNITQ.
# CMD=check sbatch --time=00:30:00 ... ; SHARD=i NSHARDS=n sbatch ... (resumable). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if [ "${CMD:-run}" = check ]; then
  $PY p48_pgate.py check
else
  $PY p48_pgate.py run --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
