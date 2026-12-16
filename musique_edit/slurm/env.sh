# nlpgpu environment for the MuSiQue OLMo jobs (sourced). Reuses selfedit's env: torch 2.13, transformers 5.19,
# accelerate in selfedit/pydeps, OLMo-3.1-32B-Instruct in selfedit/.hf_cache.
source /mnt/nlpgpu-io1/data/mariey/selfedit/phase0/slurm/env.sh
export SELFEDIT_PHASE0=/mnt/nlpgpu-io1/data/mariey/selfedit/phase0
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
