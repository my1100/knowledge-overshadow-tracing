#!/bin/bash
#SBATCH --job-name=hknow-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=03:00:00
# Direction 7 CPU probes. MODE=dev (freezes) | test (scored once). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
M=${MODE:-dev}
$PY p55_helmetknow.py report --mode "$M" > out_hknow/report_$M.md
echo "written out_hknow/report_$M.md"
