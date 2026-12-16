#!/bin/bash
#SBATCH --job-name=ground-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p6_grounding.py report --results out_ground/results.jsonl --out out_ground/report.md
