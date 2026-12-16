#!/bin/bash
#SBATCH --job-name=ideas4
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
# Four ideas (23, 10, 12, 5), signals and decodes (PREREG_M3SQ.md "Four ideas ..."). GPU busy with forward passes only;
# arms are scored afterwards on CPU (ideas4_report.sbatch).
# CMD=check sbatch --time=00:40:00 ... ; SHARD=i NSHARDS=n sbatch ... (resumable).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
if [ "${CMD:-run}" = check ]; then
  $PY p42_ideas4.py check
else
  $PY p42_ideas4.py run --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}"
fi
