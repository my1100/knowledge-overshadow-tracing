#!/bin/bash
#SBATCH --job-name=borrowed-sentcheck
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200,hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=00:40:00
# Sentence check for the borrowed subset: OLMo-3.1-32B-Instruct (vLLM, greedy, 20 tokens) on 93 one-sentence prompts.
# GPU busy for the whole job (model load + generation). Scoring is a CPU step. Submit from selfedit/datasets/borrowed_check/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY sentence_check.py gen
