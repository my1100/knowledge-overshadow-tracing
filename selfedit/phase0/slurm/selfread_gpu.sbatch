#!/bin/bash
#SBATCH --job-name=selfread-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# GPU job: screen -> run -> report on Qwen3.5-27B with 2 x 48 GB A6000s.
# Submit from selfedit/phase0 (after selfread_setup.sbatch).  Detailed log: logs/selfread.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB}
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
bash run_selfread.sh
