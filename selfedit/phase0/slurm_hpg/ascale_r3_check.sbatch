#!/bin/bash
#SBATCH --job-name=ascale_r3_check
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:30:00
# Attention-scaling variants, round 3 (PREREG_M3SQ.md): exactness checks on OLMo-3.1-32B + timing of one 8K and one
# 32K borrowed target. Exits non-zero unless every check passes, so the run jobs (afterok) start only after a PASS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
mkdir -p out_ascale/r3
$PY p58_ascale_r3.py check --timing | tee out_ascale/r3/check.log
grep -q "\[check\] PASS" out_ascale/r3/check.log
