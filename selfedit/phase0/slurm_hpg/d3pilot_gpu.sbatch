#!/bin/bash
#SBATCH --job-name=d3pilot
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=03:00:00
# Direction 3 pilot, read-only (PREREG_M3SQ.md review section, 2026-12-08). SHARD=i NSHARDS=n; resumable.
# Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p50_d3pilot.py run --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
