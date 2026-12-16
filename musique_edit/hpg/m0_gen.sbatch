#!/bin/bash
#SBATCH --job-name=musique-m0
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40gb
#SBATCH --time=03:00:00
# PREREG_MUSIQUE.md step 0: gpt-oss-120b (MXFP4, transformers, eager attention) greedy answers on 300 MuSiQue dev
# items; GPU busy for the whole job (generation only). Scoring is a separate CPU step. Submit from musique_edit/.
# B200: MXFP4 kernels; ~61 GB weights. Resumes from out_m0/gen.jsonl.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
export XDG_CACHE_HOME=$BLUE/.cache TRITON_CACHE_DIR=$BLUE/.cache/triton
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY m0_baseline.py gen "$@"
