#!/bin/bash
#SBATCH --job-name=borrow-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
# CPU probes for Direction 5. MODE=dev (freezes site, layer, C, tau) | test | h3 (each scored once). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
M=${MODE:-dev}
$PY p52_borrowknow.py report --mode "$M" > out_borrow/report_$M.md
echo "report written: out_borrow/report_$M.md"
