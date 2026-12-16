#!/bin/bash
#SBATCH --job-name=kc_check
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40gb
#SBATCH --time=00:30:00
# M3-SQ-W on Llama-2-7b-chat (PREREG_M3SQ.md, MemoTrap and NQ-Swap): exactness checks + timing. Exits non-zero unless
# every check passes, so the run jobs (afterok) start only after a PASS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p60_kc.py check | tee out_kc/check.log
grep -q "\[check\] PASS" out_kc/check.log
