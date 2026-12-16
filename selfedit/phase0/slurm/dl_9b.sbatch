#!/bin/bash
#SBATCH --job-name=dl-9b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
# downloads allenai/Olmo-3-7B-Instruct into selfedit/.hf_cache (was Qwen/Qwen3.5-9B; switched 2026-12-04, no-Chinese-LLM rule).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("allenai/Olmo-3-7B-Instruct", max_workers=8)
print("downloaded to", p)
PY
