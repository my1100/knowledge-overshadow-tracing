#!/bin/bash
#SBATCH --job-name=cf-ko-gen
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200,hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=00:45:00
# CounterFact in-context overshadowing set (DESIGN.md): OLMo models (TAGS), vLLM greedy, 1,125 short prompts each.
# GPU busy throughout (load + generation); scoring is a CPU step. Submit from selfedit/datasets/counterfact_ko/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
for t in ${TAGS:-olmo3-7b olmo2-13b}; do $PY ko_run.py gen $t; done
