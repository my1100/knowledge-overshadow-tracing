#!/bin/bash
#SBATCH --job-name=kc_run
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40gb
#SBATCH --time=08:00:00
# M3-SQ-W on Llama-2-7b-chat, one part of the items; resumable (skips items already written).
# sbatch --export=ALL,PART=0,NPARTS=4 slurm_hpg/kc_run.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p60_kc.py run --part "${PART:-0}" --nparts "${NPARTS:-4}"
