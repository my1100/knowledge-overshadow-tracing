#!/bin/bash
#SBATCH --job-name=selfread-setup
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
# CPU job: adds accelerate (into pydeps/, leaving the guardrail venv untouched) and
# downloads allenai/Olmo-3.1-32B-Instruct into selfedit/.hf_cache (was Qwen/Qwen3.5-27B; switched 2026-12-04, no-Chinese-LLM rule).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
"$PY" -m pip install --no-deps --target "$PYDEPS" accelerate
"$PY" - <<'PY'
import os, accelerate, transformers, torch
print("accelerate", accelerate.__version__, "transformers", transformers.__version__, "torch", torch.__version__)
from huggingface_hub import snapshot_download
p = snapshot_download("allenai/Olmo-3.1-32B-Instruct", max_workers=8)
print("downloaded to", p)
from transformers import AutoConfig, AutoTokenizer
c = AutoConfig.from_pretrained("allenai/Olmo-3.1-32B-Instruct"); print("arch", c.architectures, "model_type", c.model_type)
AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Instruct"); print("tokenizer ok")
PY
du -sh "$HF_HOME"
