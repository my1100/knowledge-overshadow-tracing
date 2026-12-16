# Shared environment for the nlpgpu SLURM jobs (sourced, not run).
ROOT=/mnt/nlpgpu-io1/data/mariey
export PY=$ROOT/reliability/guardrail/venv/bin/python        # torch 2.13, transformers 5.19
export PYDEPS=$ROOT/selfedit/pydeps                           # accelerate, installed by selfread_setup
export PYTHONPATH=$PYDEPS${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=$ROOT/selfedit/.hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
