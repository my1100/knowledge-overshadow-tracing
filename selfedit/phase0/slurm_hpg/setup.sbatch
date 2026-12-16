#!/bin/bash
#SBATCH --job-name=selfedit-setup
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=03:00:00
# CPU only. Builds the conda env (if missing; python + pip from conda-forge, the rest by pip inside it) and downloads OLMo-3.1-32B-Instruct (~64 GB, ungated) to /blue.
# The pinned versions are the ones the out_olmo32_dev records were made with on nlpgpu.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$HF_HOME"
[ -x "$PY" ] || CONDARC=/dev/null conda create -y -p "$ENVDIR" --override-channels -c conda-forge python=3.12 pip
$PY -m pip install "torch==2.13.*" || $PY -m pip install torch
$PY -m pip install "transformers==5.19.*" || $PY -m pip install transformers
$PY -m pip install accelerate safetensors huggingface_hub numpy scipy scikit-learn
$PY -c "import torch, transformers, sklearn, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'transformers', transformers.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__)"
$PY - <<'P'
from huggingface_hub import snapshot_download
print("downloaded to", snapshot_download("allenai/Olmo-3.1-32B-Instruct", max_workers=4))
P
du -sh "$HF_HOME"
