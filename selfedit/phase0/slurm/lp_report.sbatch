#!/bin/bash
#SBATCH --job-name=icp-lp-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p9_lp.py report --results out_icp_dev/results.jsonl out_icp/results.jsonl --lp out_icp/lp2.jsonl --out out_icp/lp.md
