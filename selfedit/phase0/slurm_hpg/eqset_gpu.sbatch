#!/bin/bash
#SBATCH --job-name=eqset-gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200,hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=01:15:00
# Fresh EntityQuestions set (PREREG_M3SQ.md "Experiment 1: bare-answer guard ..."): vLLM screen of 56,000 questions, build
# (seconds, CPU), greedy drafts; one model load.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY p43_eqset.py "${CMD:-gpu}"
