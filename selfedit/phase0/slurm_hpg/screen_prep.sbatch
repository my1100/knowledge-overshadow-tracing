#!/bin/bash
#SBATCH --job-name=screen-prep
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24gb
#SBATCH --time=01:30:00
# Overshadowing screen (PREREG_M3SQ.md, 2026-12-12), CPU stage. Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY p59_screen.py helmet-build && $PY p59_screen.py eq-pool
