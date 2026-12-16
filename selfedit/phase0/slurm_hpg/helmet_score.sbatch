#!/bin/bash
#SBATCH --job-name=helmet-score
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:15:00
# Direction 6 step 0 scoring (CPU). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
[ "${HSET:-dev}" = dev ] && O=out_helmet/report_pilot.md || O=out_helmet/report_${HSET}.md
$PY p54_helmet.py score > "$O"
echo written
