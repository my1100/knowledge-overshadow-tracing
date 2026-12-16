#!/bin/bash
#SBATCH --job-name=wproj
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=03:30:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
# Weight-edit go/no-go check, read-only (PREREG_M3SQ.md, 2026-12-06). CMD=check|run. Submit from selfedit/phase0.
$PY p45_wproj.py "${CMD:-run}"
