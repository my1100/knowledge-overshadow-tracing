#!/bin/bash
#SBATCH --job-name=lprobe-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=06:00:00
# CPU probes for Direction 1. MODE=dev (freezes site, layer, C) or MODE=test (scored once). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
M=${MODE:-dev}
$PY p47_lprobe.py report --mode "$M" > out_lprobe/report_$M.md
echo "report written: out_lprobe/report_$M.md"
