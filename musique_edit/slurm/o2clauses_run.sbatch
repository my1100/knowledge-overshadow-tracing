#!/bin/bash
#SBATCH --job-name=musique-o2clauses
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128GB
#SBATCH --time=04:00:00
# Offline count: option 2's per-token alpha mapped onto clause units (no generation). PART=i NPARTS=n sbatch ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export MAXMEM=${MAXMEM:-44GiB}
$PY posthoc/o2_clauses.py run --part "${PART:-0}" --nparts "${NPARTS:-1}"
