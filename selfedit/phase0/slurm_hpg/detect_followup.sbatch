#!/bin/bash
#SBATCH --job-name=detect-followup
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:30:00
# CPU stage of the detection pilot: labels, probes (cross-fit), metrics, bootstrap.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
$PY posthoc/detect_followup.py > out_detect_pilot/followup.md
echo "report written: out_detect_pilot/report.md"
