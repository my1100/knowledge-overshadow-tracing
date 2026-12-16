#!/bin/bash
#SBATCH --job-name=m3-graded
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Phase 2 graded-edit decode (p11_m3.py graded).  SET=dev SHARD=0 NSHARDS=2 sbatch slurm/m3_graded.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p11_m3.py graded --records "out_m3/${SET:-dev}.jsonl" --out "out_m3/graded_${SET:-dev}.jsonl" --set "${SET:-dev}" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
