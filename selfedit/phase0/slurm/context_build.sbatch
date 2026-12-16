#!/bin/bash
#SBATCH --job-name=context-build
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
# CPU job: fetch the public PopQA table (canonical answers) and build the context-needed prompts.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
mkdir -p data_context out_context
if [ ! -s data_context/popQA.tsv ]; then
  $PY - <<'PY'
from huggingface_hub import hf_hub_download, list_repo_files
fs = list_repo_files("akariasai/PopQA", repo_type="dataset"); print("repo files:", fs)
name = next(f for f in fs if f.lower().endswith(".tsv")) if any(f.lower().endswith(".tsv") for f in fs) else None
if name:
    import shutil; shutil.copy(hf_hub_download("akariasai/PopQA", name, repo_type="dataset"), "data_context/popQA.tsv")
else:
    from datasets import load_dataset
    load_dataset("akariasai/PopQA")["test"].to_csv("data_context/popQA.tsv", sep="\t", index=False)
PY
fi
head -c 400 data_context/popQA.tsv; echo
$PY p5_context.py build --tsv data_context/popQA.tsv --out out_context/items.jsonl
