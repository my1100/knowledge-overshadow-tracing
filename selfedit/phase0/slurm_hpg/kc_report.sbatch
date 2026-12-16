#!/bin/bash
#SBATCH --job-name=kc_report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=00:20:00
# CPU-only scoring of the M3-SQ-W Llama-2 runs -> out_kc/report.md
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY p60_kc.py report
