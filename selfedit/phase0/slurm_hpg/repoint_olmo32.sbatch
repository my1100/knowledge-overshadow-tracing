#!/bin/bash
#SBATCH --job-name=rp-olmo32
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60gb
#SBATCH --time=03:00:00
# Re-pointing on OLMo-3.1-32B, the fair test (PREREG_M3SQ.md; HiPerGator amendment 2026-12-04). GPU busy with forward
# passes only. CMD=check sbatch --time=00:40:00 ... ; SHARD=i NSHARDS=n sbatch ... (resumable).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
M=allenai/Olmo-3.1-32B-Instruct
if [ "${CMD:-run}" = check ]; then
  $PY p35_repoint.py check --model $M --items out_olmo32_dev/items.jsonl
else
  $PY p35_repoint.py run --model $M --items out_olmo32_dev/items.jsonl --out out_repoint_olmo32/results.jsonl --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
