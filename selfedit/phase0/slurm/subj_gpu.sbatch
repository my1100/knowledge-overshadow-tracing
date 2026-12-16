#!/bin/bash
#SBATCH --job-name=subj-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# subject-span probe (p14_subject.py probe; dev sets only).  SET=dev SHARD=0 NSHARDS=3 sbatch slurm/subj_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p out_subj
$PY p14_subject.py probe --set "${SET:-dev}" --out "out_subj/${SET:-dev}.jsonl" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-}
