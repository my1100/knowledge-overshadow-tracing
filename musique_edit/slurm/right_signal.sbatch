#!/bin/bash
#SBATCH --job-name=musique-right-signal
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128GB
#SBATCH --time=12:00:00
# PREREG_MUSIQUE.md "Clause outlier rule on the right items", stage signal, on nlpgpu: OLMo-3.1-32B bf16 over 2 x A6000 (device_map auto).
# PART=i NPARTS=n sbatch slurm/right_signal.sbatch   (from musique_edit/; resumes after a time-out)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export MAXMEM=${MAXMEM:-44GiB}
nvidia-smi -L
$PY m15_olmo_right.py signal --part "${PART:-0}" --nparts "${NPARTS:-1}"
