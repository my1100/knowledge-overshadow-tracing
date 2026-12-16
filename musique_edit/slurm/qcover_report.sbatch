#!/bin/bash
#SBATCH --job-name=musique-qcover-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
# CPU report -> out_qcover/report.md. Submit with --dependency=afterany:<run jobs>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY m16_olmo_qcover.py report > /dev/null
echo "wrote out_qcover/report.md"
