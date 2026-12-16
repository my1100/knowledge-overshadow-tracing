#!/bin/bash
#SBATCH --job-name=prompting-gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200,hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80gb
#SBATCH --time=01:30:00
# GPU stage of the prompting baselines (PREREG_M3SQ.md "Cheap prompting baselines", 2026-12-04): vLLM generation only,
# GPU busy for the whole job after the model load. Uses the ngss-vllm env (vLLM 0.34; OLMo-3.1-32B already ran there).
# Resumable: (qid, arm) pairs already in out_prompting/gen.jsonl are skipped.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/ngss/hpg/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY p39_prompting.py run "$@"
