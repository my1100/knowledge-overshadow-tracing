#!/bin/bash
#SBATCH --job-name=ascale_r2_report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
# CPU report for the attention-scaling variants (dose sweep + round 2).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY p57_ascale_r2.py report > /dev/null
echo "wrote out_ascale/r2/report.md"
