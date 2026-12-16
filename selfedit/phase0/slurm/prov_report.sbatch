#!/bin/bash
#SBATCH --job-name=prov-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
# CPU job: report for p3_provenance.py results (merges shards).  OUT=out_prov sbatch slurm/prov_report.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
OUT=${OUT:-out_prov}
$PY p3_provenance.py report --results "$OUT/results.jsonl" --stats "$OUT/screen_stats.json" --out "$OUT/report.md"
