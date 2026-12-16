#!/bin/bash
#SBATCH --job-name=scale-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=16GB
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY posthoc/scale_dev.py > posthoc/scale_dev.md
