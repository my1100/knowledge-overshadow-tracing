#!/bin/bash
#SBATCH --job-name=screen-vllm
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=03:00:00
# Overshadowing screen (PREREG_M3SQ.md, 2026-12-12), stage 1: vLLM greedy answers (HELMET bare / gold-only / context at
# 8K-32K, about 6,000 prompts; EQ bare answers, about 27,000 short prompts). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY p59_screen.py vllm
