#!/bin/bash
#SBATCH --job-name=musique-filter-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
# CPU report -> out_filter/report.md. Submit with --dependency=afterany:<edit jobs>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY m12_olmo_filter.py report > /dev/null
echo "wrote out_filter/report.md"
