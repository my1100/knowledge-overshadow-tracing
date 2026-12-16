#!/bin/bash
#SBATCH --job-name=pgate-cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24gb
#SBATCH --time=01:00:00
# Direction 2 (PREREG_M3SQ.md, 2026-12-08), CPU stages. CMD=probe (fit -> out_pgate/probe.npz) or
# CMD=report MODE=dev|test (-> out_pgate/report_$MODE.md). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
if [ "${CMD:-probe}" = probe ]; then
  $PY p48_pgate.py probe
else
  M=${MODE:-dev}
  $PY p48_pgate.py report --mode "$M" > out_pgate/report_$M.md
  echo "report written: out_pgate/report_$M.md"
fi
