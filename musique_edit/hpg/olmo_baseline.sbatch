#!/bin/bash
#SBATCH --job-name=musique-olmo-m0
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:30:00
# PREREG_MUSIQUE.md "OLMo-3.1-32B-Instruct baseline": two greedy passes over the 300 pilot items in the HF runner of
# selfedit/phase0/p56_ascale.py. GPU busy for the whole job (generation only); scoring is the CPU job below. Resumes.
# Submit from musique_edit/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
$PY m0_olmo.py gen
