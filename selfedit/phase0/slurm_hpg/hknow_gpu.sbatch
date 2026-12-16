#!/bin/bash
#SBATCH --job-name=hknow
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=04:00:00
# Direction 7 (PREREG_M3SQ.md): read-only teacher-forced passes over HELMET prompts (8K and 32K), check first.
# Submit from selfedit/phase0. Resumable by chunk.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p55_helmetknow.py check | tee out_hknow/check.log
grep -q "\[check\] PASS" out_hknow/check.log
for S in ${SETS:-dev test}; do $PY p55_helmetknow.py run --set "$S"; done
