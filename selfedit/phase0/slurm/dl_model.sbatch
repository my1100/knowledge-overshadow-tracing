#!/bin/bash
#SBATCH --job-name=dl-model
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
# downloads an ungated model into selfedit/.hf_cache.  MODEL=allenai/Olmo-3-7B-Instruct sbatch slurm/dl_model.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', max_workers=8))"
