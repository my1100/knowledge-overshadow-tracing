#!/bin/bash
#SBATCH --job-name=musique-m2
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40gb
#SBATCH --time=03:00:00
# PREREG_MUSIQUE.md steps 1-3: gpt-oss-120b self-editing (internals pass, attention scaling, editor generation,
# reruns), all GPU work; the report is a separate CPU step. Stages resume from out_<items>/. Submit from musique_edit/.
# Example: sbatch hpg/m2_run.sbatch --items smoke --arms RERUN,T,A,B --band mid
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source /blue/schroedern/mariey.upenn/selfedit/phase0/slurm_hpg/env.sh
export XDG_CACHE_HOME=$BLUE/.cache TRITON_CACHE_DIR=$BLUE/.cache/triton
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY m2_selfedit.py run "$@"
