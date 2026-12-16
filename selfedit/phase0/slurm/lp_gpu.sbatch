#!/bin/bash
#SBATCH --job-name=icp-lp
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Gold-answer log-probs before/after the M2 edit (p9_lp.py run).
#   RESULTS=out_icp/results.jsonl OUT=out_icp/lp.jsonl SHARD=0 NSHARDS=3 sbatch slurm/lp_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY p9_lp.py run --results $RESULTS --out "$OUT" --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
