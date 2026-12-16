#!/usr/bin/env bash
# Same experiments as run_followups.sh, on four GPUs:
#   stream AB (GPUS_AB): A voting (2 shards) -> B verifier, on the Phase 0 set
#   stream C  (GPUS_C) : C sharp testbed data -> probe -> edits -> voting (2 shards) -> verifier
# C does not depend on A/B, so the streams run concurrently. Resumable.
#   GPUS_AB="0 1" GPUS_C="2 3" bash run_followups_parallel.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/marie/.ssh/myenv/bin/python}
BATCH=${BATCH:-32}
read -r A1 A2 <<< "${GPUS_AB:-0 1}"
read -r C1 C2 <<< "${GPUS_C:-2 3}"
mkdir -p logs

vote_sharded() {   # probe out gpu1 gpu2 tag
  local probe=$1 out=$2 g1=$3 g2=$4 tag=$5
  CUDA_VISIBLE_DEVICES=$g1 $PY p0_vote.py run --probe "$probe" --out "$out.s0" --device cuda:0 \
      --shard 0 --nshards 2 > "logs/${tag}_vote_s0.log" 2>&1 &
  local p1=$!
  CUDA_VISIBLE_DEVICES=$g2 $PY p0_vote.py run --probe "$probe" --out "$out.s1" --device cuda:0 \
      --shard 1 --nshards 2 > "logs/${tag}_vote_s1.log" 2>&1 &
  local p2=$!
  wait $p1; wait $p2
  cat "$out.s0" "$out.s1" > "$out"
}

stream_ab() {
  set -euo pipefail
  echo "[AB] start $(date)"
  vote_sharded data/probe.jsonl data/vote.jsonl "$A1" "$A2" A
  $PY p0_vote.py analyze --vote data/vote.jsonl --pairs data/pairs_ans.jsonl --stage1 data/stage1_ans.jsonl --out out_vote > /dev/null
  echo "[AB] A done $(date)"
  CUDA_VISIBLE_DEVICES=$A1 $PY p0_verify.py run --vote data/vote.jsonl --out data/verify.jsonl --device cuda:0
  $PY p0_verify.py analyze --verify data/verify.jsonl --vote data/vote.jsonl --pairs data/pairs_ans.jsonl --stage1 data/stage1_ans.jsonl --out out_verify > /dev/null
  echo "[AB] B done $(date)"
}

stream_c() {
  set -euo pipefail
  local S=data_sharp
  mkdir -p $S out_sharp
  echo "[C] start $(date)"
  [ -s $S/stage1.jsonl ] || $PY p0_data.py stage1 --out $S --n-targets 400 --n-partners 40 --seed 1
  CUDA_VISIBLE_DEVICES=$C1 $PY p0_data.py answer --inp $S/stage1.jsonl --out $S/stage1_ans.jsonl --device cuda:0 --batch "$BATCH"
  [ -s $S/pairs.jsonl ] || $PY p0_data.py pairs --inp $S/stage1_ans.jsonl --out $S/pairs.jsonl --partners-per-target 4 --templates A,B,C --seed 1
  CUDA_VISIBLE_DEVICES=$C1 $PY p0_data.py answer --inp $S/pairs.jsonl --out $S/pairs_ans.jsonl --device cuda:0 --batch "$BATCH"
  $PY p0_data.py law --pairs $S/pairs_ans.jsonl --out out_sharp
  [ -s $S/probe_set.jsonl ] || $PY p0_data.py select --solo $S/stage1_ans.jsonl --pairs $S/pairs_ans.jsonl --out $S/probe_set.jsonl \
      --partner-only --n-each 200 --n-natural 0 --n-null 0 --n-filler 150 --seed 1
  CUDA_VISIBLE_DEVICES=$C1 $PY p0_probe.py probe --items $S/probe_set.jsonl --out $S/probe.jsonl --device cuda:0 --chunk 32
  $PY p0_analyze.py --probe $S/probe.jsonl --pairs $S/pairs_ans.jsonl --out out_sharp/probe_mild --pair mild --pi-partner > /dev/null
  CUDA_VISIBLE_DEVICES=$C1 $PY p0_probe.py edit --probe $S/probe.jsonl --edits out_sharp/probe_mild/edits.jsonl \
      --out out_sharp/probe_mild/edits_res.jsonl --device cuda:0
  $PY p0_analyze.py --probe $S/probe.jsonl --pairs $S/pairs_ans.jsonl --out out_sharp/probe_mild --pair mild --pi-partner > /dev/null
  echo "[C] probe done $(date)"
  vote_sharded $S/probe.jsonl $S/vote.jsonl "$C1" "$C2" C
  $PY p0_vote.py analyze --vote $S/vote.jsonl --pairs $S/pairs_ans.jsonl --stage1 $S/stage1_ans.jsonl --out out_sharp/vote --pi-partner > /dev/null
  CUDA_VISIBLE_DEVICES=$C1 $PY p0_verify.py run --vote $S/vote.jsonl --out $S/verify.jsonl --device cuda:0
  $PY p0_verify.py analyze --verify $S/verify.jsonl --vote $S/vote.jsonl --pairs $S/pairs_ans.jsonl --stage1 $S/stage1_ans.jsonl --out out_sharp/verify --pi-partner > /dev/null
  echo "[C] done $(date)"
}

stream_ab > logs/fu_AB.log 2>&1 &
pab=$!
stream_c > logs/fu_C.log 2>&1 &
pc=$!
rc=0
wait $pab || { echo "[followups] stream AB FAILED (logs/fu_AB.log)"; rc=1; }
wait $pc  || { echo "[followups] stream C FAILED (logs/fu_C.log)"; rc=1; }
echo "[followups] finished $(date) rc=$rc"
exit $rc
