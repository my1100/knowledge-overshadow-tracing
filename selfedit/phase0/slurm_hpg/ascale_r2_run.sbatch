#!/bin/bash
#SBATCH --job-name=ascale_r2_run
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
# Attention-scaling variants, dose sweep + round 2 (PREREG_M3SQ.md): one part of the items; resumable (skips items already written).
# sbatch --export=ALL,PART=0,NPARTS=2 slurm_hpg/ascale_r2_run.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p57_ascale_r2.py run --part "${PART:-0}" --nparts "${NPARTS:-2}"
