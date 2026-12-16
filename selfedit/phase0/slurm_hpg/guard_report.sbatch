#!/bin/bash
#SBATCH --job-name=guard-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
# CPU scoring of experiment 1 (PREREG_M3SQ.md, 2026-12-06). MODE=dev (freezes s* -> out_guard/frozen.json),
# MODE=test (scored once), MODE=posthoc (oset confirm, same-runner diagnostic; changes no verdict). Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
M=${MODE:-dev}
case $M in posthoc) OUT=out_guard_oset/report_posthoc.md;; *) OUT=out_guard/report_$M.md;; esac
mkdir -p "$(dirname $OUT)"
$PY posthoc/guard_eval.py "$M" > "$OUT"
echo "report written: $OUT"
