#!/usr/bin/env bash
# Stage 1 self-reading + Stage 2 self-edits on Qwen3.5-27B.
# Waits until NEED of GPUs 0-3 have >= FREE_MIB free for STABLE consecutive checks (60 s apart);
# never uses GPU 4 or a GPU someone else is using. Resumable; retries after CUDA OOM
# (another user taking a card mid-run).
#   bash run_selfread.sh
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/marie/.ssh/myenv/bin/python}
export HF_HOME=${HF_HOME:-/home/marie/.ssh/hf_cache} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NEED=${NEED:-3}; STABLE=${STABLE:-3}; FREE_MIB=${FREE_MIB:-23000}; MAX_TRIES=${MAX_TRIES:-10}
O=out_selfread; mkdir -p $O logs
POOLS=${POOLS:-data_gng/items.jsonl,data_sharp/probe_set.jsonl}

wait_gpus() {
  local streak=0 last="" gpus n
  while true; do
    gpus=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits \
           | awk -F', ' -v f="$FREE_MIB" '$1<=3 && ($2-$3)>=f {print $1}' | head -n "$NEED" | paste -sd, -)
    n=$(echo "$gpus" | awk -F, '{print ($0=="" ? 0 : NF)}')
    if [ "$n" -ge "$NEED" ] && [ "$gpus" = "$last" ]; then streak=$((streak + 1));
    elif [ "$n" -ge "$NEED" ]; then streak=1; else streak=0; fi
    last=$gpus
    if [ "$streak" -ge "$STABLE" ]; then echo "$gpus"; return; fi
    sleep 60
  done
}

tries=0
while true; do
  tries=$((tries + 1))
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    # Under SLURM the scheduler owns the GPUs: keep its CUDA_VISIBLE_DEVICES, no waiting.
    echo "[selfread] $(date) SLURM job $SLURM_JOB_ID, GPUs ${CUDA_VISIBLE_DEVICES:-?} (attempt $tries/$MAX_TRIES)"
    MAX_TRIES=1
  else
    echo "[selfread] $(date) waiting for $NEED free GPUs among 0-3"
    GPUS=$(wait_gpus)
    echo "[selfread] $(date) using GPUs $GPUS (attempt $tries/$MAX_TRIES)"
    export CUDA_VISIBLE_DEVICES=$GPUS
  fi
  (
    set -e
    [ -s $O/examples.jsonl ] || $PY p2_selfread.py screen --pools "$POOLS" --out $O/examples.jsonl \
        --n-over 16 --n-ctrl 6 --max-screen 600 --per-rel 4
    $PY p2_selfread.py run --examples $O/examples.jsonl --out $O/results.jsonl
    $PY p2_selfread.py report --results $O/results.jsonl --stats $O/examples.jsonl.stats.json --out $O/report.md
  ) >> logs/selfread.log 2>&1
  rc=$?
  echo "[selfread] $(date) attempt $tries exited with $rc"
  if [ "$rc" -eq 0 ]; then echo "[selfread] done"; exit 0; fi
  if tail -n 40 logs/selfread.log | grep -q "OutOfMemoryError" && [ "$tries" -lt "$MAX_TRIES" ]; then
    echo "[selfread] CUDA OOM (a GPU was taken); waiting again"
  else
    exit "$rc"
  fi
done
