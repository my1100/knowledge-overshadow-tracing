#!/bin/bash
#SBATCH --job-name=dir1x
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=03:30:00
# Direction 1 follow-ups F1-F3 (PREREG_M3SQ.md review section, 2026-12-08). PARTS="f1 f2" or "f3". Resumable.
# Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
for p in ${PARTS:-f1 f2 f3}; do
  $PY p49_dir1x.py run --part "$p"
done
