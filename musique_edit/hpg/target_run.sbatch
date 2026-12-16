#!/bin/bash
#SBATCH --job-name=musique-target
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
# PREREG_MUSIQUE.md "Targeted overshadower / overshadowee clauses": 9 arms on the 128 wrong items, one job, in the HF runner of
# selfedit/phase0/p56_ascale.py. GPU busy for the whole job (generation only); scoring is the CPU job below. Resumes.
# Submit from musique_edit/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY m6_olmo_target.py run
