#!/bin/bash
#SBATCH --job-name=borrow
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:30:00
# Direction 5, borrow awareness (PREREG_M3SQ.md, 2026-12-09): read-only teacher-forced passes, no generation.
# CMD=check sbatch --time=00:30:00 ... ; SETS="dev test h3 bare" sbatch ... (resumable by chunk). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if [ "${CMD:-run}" = check ]; then
  $PY p52_borrowknow.py check
else
  for S in ${SETS:-dev test h3 bare}; do $PY p52_borrowknow.py run --set "$S"; done
fi
