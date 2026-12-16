#!/bin/bash
#SBATCH --job-name=subsets-gptoss
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
# gpt-oss-120b (vLLM) on the borrowed and shared subsets: 27 x 3 + 239 x 2 = 559 generations, GPU busy throughout.
# Scoring is a separate CPU step (python eval_gptoss.py score). Submit from selfedit/datasets/gptoss/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY eval_gptoss.py gen
