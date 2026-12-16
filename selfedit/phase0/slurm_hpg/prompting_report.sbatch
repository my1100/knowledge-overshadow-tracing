#!/bin/bash
#SBATCH --job-name=prompting-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
# CPU stage of the prompting baselines: parsing, labels, metrics, bootstrap.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY p39_prompting.py report > out_prompting/report.md
echo "report written: out_prompting/report.md"
