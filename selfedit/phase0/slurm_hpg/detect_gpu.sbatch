#!/bin/bash
#SBATCH --job-name=detect-pilot
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200,hpg-rtx6000
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
# GPU stage of the detection pilot (PREREG_M3SQ.md "Hallucination-detection pilot on OLMo-3.1-32B"): one GPU, kept busy
# by forward passes and sampling only. Scoring runs afterwards in a CPU-only job (detect_report.sbatch).
# Resumable: a rerun skips prompts already in out_detect_pilot/signals.jsonl.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-88GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY p38_detect.py run
