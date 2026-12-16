#!/bin/bash
#SBATCH --job-name=method-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p8_method.py report --results out_method/results.jsonl --items out_method/items.jsonl --out out_method/report.md
