#!/bin/bash
#SBATCH --job-name=musique-strength-selftest
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=p_nlp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
# CPU selftest of m10_olmo_strength.py on a tiny random OLMo-3. Submit from musique_edit/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh
$PY m10_olmo_strength.py selftest
