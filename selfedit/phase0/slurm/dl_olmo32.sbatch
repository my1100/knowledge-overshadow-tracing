#!/bin/bash
#SBATCH --job-name=dl-olmo32
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=8
#SBATCH --mem=16GB
#SBATCH --time=06:00:00
# downloads allenai/Olmo-3.1-32B-Instruct (ungated) into selfedit/.hf_cache.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY - <<'P'
from huggingface_hub import snapshot_download
p = snapshot_download("allenai/Olmo-3.1-32B-Instruct", max_workers=8)
print("downloaded to", p)
P
