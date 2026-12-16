#!/bin/bash
#SBATCH --job-name=ideas4-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
# CPU scoring of the four ideas. MODE=dev (freezes the dev choices) or MODE=confirm (scored once).  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY posthoc/ideas4_eval.py "${MODE:-dev}" > out_ideas4/report_${MODE:-dev}.md
echo "report written: out_ideas4/report_${MODE:-dev}.md"
