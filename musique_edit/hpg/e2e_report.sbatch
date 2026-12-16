#!/bin/bash
#SBATCH --job-name=musique-e2e-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=00:15:00
# CPU report for the end-to-end M3-SQ-W run -> out_e2e/report.md. Submit with --dependency=afterok:<gen job>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
$PY m3_olmo_e2e.py report > /dev/null
echo "wrote out_e2e/report.md"
