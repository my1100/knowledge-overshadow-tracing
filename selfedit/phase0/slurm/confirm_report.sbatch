#!/bin/bash
#SBATCH --job-name=confirm-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p4_confirm.py report --results out_confirm/results.jsonl --out out_confirm/report.md
