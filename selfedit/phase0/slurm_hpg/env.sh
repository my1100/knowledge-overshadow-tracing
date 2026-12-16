# HiPerGator environment for the selfedit jobs (sourced, not run). Replaces slurm/env.sh (nlpgpu paths).
# Conda env where ~/.condarc puts envs (/blue); model weights, pip cache and all job I/O on /blue.
# The conda package cache goes to the job's local scratch: conda crashed (bus error) reading metadata cached on /blue.
BLUE=/blue/schroedern/mariey.upenn
module load conda/26.7 >/dev/null 2>&1 || module load conda >/dev/null 2>&1
export ENVDIR=$BLUE/.conda/envs/selfedit
export PY=$ENVDIR/bin/python
export HF_HOME=$BLUE/selfedit/.hf_cache
export PIP_CACHE_DIR=$BLUE/.cache/pip
export CONDA_PKGS_DIRS=${SLURM_TMPDIR:-/tmp/$USER}/conda_pkgs
export PYTHONNOUSERSITE=1
