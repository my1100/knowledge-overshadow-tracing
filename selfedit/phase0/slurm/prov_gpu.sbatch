#!/bin/bash
#SBATCH --job-name=prov-27b
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
# Stage 1 v2 (p3_provenance.py) on Qwen3.5-27B, 2 x 48 GB A6000.  Submit from selfedit/phase0:
#   STEP=screen OUT=out_prov sbatch slurm/prov_gpu.sbatch
#   STEP=run OUT=out_prov SHARD=0 NSHARDS=2 sbatch slurm/prov_gpu.sbatch
# Extra arguments for p3_provenance.py go in ARGS (e.g. ARGS="--n-natural 30").
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-44GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=${OUT:-out_prov}; mkdir -p "$OUT" logs
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
case "$STEP" in
  screen) $PY p3_provenance.py screen --outdir "$OUT" ${ARGS:-} ;;
  run)    $PY p3_provenance.py run --examples "$OUT/examples.jsonl" --out "$OUT/results.jsonl" \
              --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" ${ARGS:-} ;;
  smoke)  $PY p3_provenance.py screen --outdir "$OUT" ${ARGS:-}
          $PY p3_provenance.py run --examples "$OUT/examples.jsonl" --out "$OUT/results.jsonl"
          $PY p3_provenance.py report --results "$OUT/results.jsonl" --stats "$OUT/screen_stats.json" \
              --out "$OUT/report.md" ;;
  *) echo "unknown STEP=$STEP"; exit 2 ;;
esac
