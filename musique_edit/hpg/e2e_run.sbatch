#!/bin/bash
#SBATCH --job-name=musique-e2e
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=05:00:00
# PREREG_MUSIQUE.md "End-to-end M3-SQ-W and edit variants": steps 1-5 and the joint top-k edit arms per item (44 edits), one part, in the HF runner of
# selfedit/phase0/p56_ascale.py. GPU busy for the whole job (generation only); scoring is the CPU job below. Resumes.
# Submit from musique_edit/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY m3_olmo_e2e.py run --part "${PART:-0}" --nparts "${NPARTS:-2}"
