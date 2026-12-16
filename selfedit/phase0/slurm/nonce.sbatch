#!/bin/bash
#SBATCH --job-name=nonce
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Dataset check (p37_nonce.py).  MODEL=allenai/Olmo-3-7B-Instruct TAG=olmo7 sbatch slurm/nonce.sbatch  (32B: add --gpus=2)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p37_nonce.py --model "$MODEL" --out "out_dataset_check/$TAG.jsonl"
