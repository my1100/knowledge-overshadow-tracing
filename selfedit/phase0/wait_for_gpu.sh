#!/usr/bin/env bash
# Wait for a GPU that has had >= NEED_MIB free for STABLE consecutive checks
# (60 s apart), then run Phase 0 on it. Never touches GPUs in use by someone
# else. If the run dies with CUDA OOM (another user grabbed the card), go back
# to waiting and retry; run_phase0.sh resumes where it stopped.
#   NEED_MIB=17000 STABLE=3 MAX_TRIES=20 bash wait_for_gpu.sh
set -uo pipefail
cd "$(dirname "$0")"
NEED_MIB=${NEED_MIB:-17000}
STABLE=${STABLE:-3}
MAX_TRIES=${MAX_TRIES:-20}
mkdir -p logs
tries=0; streak=0; last=""
while true; do
  gpu=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
        | awk -F', ' -v need="$NEED_MIB" '($2-$3)>=need {print $1; exit}')
  if [ -n "$gpu" ] && [ "$gpu" = "$last" ]; then streak=$((streak + 1));
  elif [ -n "$gpu" ]; then streak=1; else streak=0; fi
  last=$gpu
  if [ "$streak" -ge "$STABLE" ]; then
    tries=$((tries + 1))
    log=logs/phase0_gpu$gpu.log
    echo "[wait_for_gpu] $(date) GPU $gpu free for $streak checks; attempt $tries/$MAX_TRIES"
    echo "===== attempt $tries $(date)" >> "$log"
    CUDA_VISIBLE_DEVICES=$gpu DEV=cuda:0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      bash run_phase0.sh >> "$log" 2>&1
    rc=$?
    echo "[wait_for_gpu] $(date) attempt $tries exited with $rc (log: $log)"
    if [ "$rc" -eq 0 ]; then exit 0; fi
    if tail -n 30 "$log" | grep -q "OutOfMemoryError" && [ "$tries" -lt "$MAX_TRIES" ]; then
      echo "[wait_for_gpu] CUDA OOM (GPU taken by another job); waiting again"
      streak=0; last=""
    else
      exit "$rc"
    fi
  fi
  sleep 60
done
