#!/bin/bash
#SBATCH --job-name=rp-olmo32
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
# Re-pointing on OLMo-3.1-32B (p35_repoint.py).  CMD=check sbatch ... ; SHARD=i NSHARDS=n sbatch ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=allenai/Olmo-3.1-32B-Instruct
if [ "${CMD:-run}" = check ]; then
  $PY p35_repoint.py check --model $M --items out_olmo32_dev/items.jsonl
else
  $PY p35_repoint.py run --model $M --items out_olmo32_dev/items.jsonl --out out_repoint_olmo32/results.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
