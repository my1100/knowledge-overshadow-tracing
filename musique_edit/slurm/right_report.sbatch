#!/bin/bash
#SBATCH --job-name=musique-right-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
# CPU report -> out_right/report.md. Submit with --dependency=afterany:<edit jobs>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY m15_olmo_right.py report > /dev/null
echo "wrote out_right/report.md"
