#!/bin/bash
#SBATCH --job-name=musique-units
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:45:00
# CPU only. Builds the musique-prep conda env if missing (python from conda-forge; spaCy + en_core_web_sm by pip inside
# it), then the clause/phrase units for the dev items (PREREG_MUSIQUE.md, steps 1-3 "Units"). Submit from musique_edit/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
BLUE=/blue/schroedern/mariey.upenn
module load conda/26.7 >/dev/null 2>&1 || module load conda >/dev/null 2>&1
ENVDIR=$BLUE/.conda/envs/musique-prep
PY=$ENVDIR/bin/python
export PIP_CACHE_DIR=$BLUE/.cache/pip CONDA_PKGS_DIRS=${SLURM_TMPDIR:-/tmp/$USER}/conda_pkgs PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
if [ ! -x "$PY" ]; then
  CONDARC=/dev/null conda create -y -p "$ENVDIR" --override-channels -c conda-forge python=3.12 pip
  $PY -m pip install "spacy==3.8.*"
  $PY -m spacy download en_core_web_sm
fi
$PY -c "import spacy; n=spacy.load('en_core_web_sm'); print('spacy', spacy.__version__, 'en_core_web_sm', n.meta['version'])"
[ $# -eq 0 ] && set -- --ids dev_ids.json --out units_dev.jsonl
$PY m1_units.py "$@"
