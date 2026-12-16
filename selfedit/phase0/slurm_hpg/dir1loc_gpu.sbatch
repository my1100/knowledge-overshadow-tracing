#!/bin/bash
#SBATCH --job-name=dir1loc
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=03:00:00
# Direction 4 step 0 (PREREG_M3SQ.md, 2026-12-08): F5 twin patching (sharded), F6 echo-S. PARTS, SHARD, NSHARDS.
# Read-only (activation patching, no weight change). Resumable. Submit from selfedit/phase0.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm_hpg/env.sh
export HF_HUB_OFFLINE=1 MAXMEM=${MAXMEM:-150GiB} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi -L
for p in ${PARTS:-f5}; do
  if [ "$p" = f6 ]; then $PY p51_dir1loc.py run --part f6; else $PY p51_dir1loc.py run --part f5 --shard "${SHARD:-0}" --nshards "${NSHARDS:-2}"; fi
done
