#!/bin/bash
#SBATCH --job-name=m3t-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p12_m3.py report --results out_m3_test/results.jsonl --m2 out_icp/results.jsonl --out out_m3_test/report.md
