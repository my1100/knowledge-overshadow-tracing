#!/bin/bash
#SBATCH --job-name=icp-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
# RESULTS="out_icp_dev/results.jsonl out_icp/results.jsonl" REPORT=out_icp/report.md sbatch slurm/icp_report.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY p9_icp.py report --results ${RESULTS:-out_icp/results.jsonl} --out "${REPORT:-out_icp/report.md}"
