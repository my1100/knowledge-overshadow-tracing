#!/bin/bash
#SBATCH --job-name=portcheck
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
# OLMo port check (p36_portcheck.py).  MODEL=allenai/Olmo-3-7B-Instruct sbatch slurm/portcheck.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p36_portcheck.py --model "${MODEL:-allenai/Olmo-3-7B-Instruct}"
