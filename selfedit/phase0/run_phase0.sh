#!/usr/bin/env bash
# Full Phase 0 pipeline on OLMo-2-1124-7B-Instruct. Resumable: every stage
# skips work already written to its output file.
#   DEV=cuda:0 CUDA_VISIBLE_DEVICES=<gpu> bash run_phase0.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/marie/.ssh/myenv/bin/python
DEV=${DEV:-cuda:0}
BATCH=${BATCH:-32}
mkdir -p data logs
echo "[run_phase0] start $(date) DEV=$DEV CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

[ -s data/stage1.jsonl ] || $PY p0_data.py stage1 --out data
$PY p0_data.py answer --inp data/stage1.jsonl --out data/stage1_ans.jsonl --device "$DEV" --batch "$BATCH"
$PY p0_data.py pairs  --inp data/stage1_ans.jsonl --out data/pairs.jsonl
$PY p0_data.py answer --inp data/pairs.jsonl --out data/pairs_ans.jsonl --device "$DEV" --batch "$BATCH"
[ -s data/probe_set.jsonl ] || $PY p0_data.py select --solo data/stage1_ans.jsonl --pairs data/pairs_ans.jsonl --out data/probe_set.jsonl
$PY p0_probe.py probe --items data/probe_set.jsonl --out data/probe.jsonl --device "$DEV" --chunk 32

for p in strong mild; do
  $PY p0_analyze.py --probe data/probe.jsonl --pairs data/pairs_ans.jsonl --out "out_$p" --pair "$p" > /dev/null
  $PY p0_probe.py edit --probe data/probe.jsonl --edits "out_$p/edits.jsonl" --out "out_$p/edits_res.jsonl" --device "$DEV"
  $PY p0_analyze.py --probe data/probe.jsonl --pairs data/pairs_ans.jsonl --out "out_$p" --pair "$p" > /dev/null
done
echo "[run_phase0] done $(date)"
