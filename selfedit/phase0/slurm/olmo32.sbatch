#!/bin/bash
#SBATCH --job-name=olmo32
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
# Experiment 2 on OLMo-3.1-32B-Instruct.  WHAT=m3|baseline|check SHARD=i NSHARDS=n sbatch slurm/olmo32.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=allenai/Olmo-3.1-32B-Instruct
case "${WHAT:-m3}" in
  check)    $PY p36_portcheck.py --model $M ;;
  m3)       $PY p12_m3.py run --model $M --items out_olmo32_dev/items.jsonl --subject selfq --whole \
              --out out_olmo32_dev/results.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ;;
  baseline) $PY p17_baseline.py run --model $M --items out_olmo32_dev/items.jsonl --out out_olmo32_dev/baseline.jsonl \
              --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ;;
esac
