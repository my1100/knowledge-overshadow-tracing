#!/bin/bash
#SBATCH --job-name=rp-olmo32-report
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
# CPU stage of the OLMo re-pointing test.  Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
$PY posthoc/repoint_olmo_eval.py > out_repoint_olmo32/report.md
echo "report written: out_repoint_olmo32/report.md"
