#!/usr/bin/env bash
# Go/no-go data: fresh sharp-testbed targets (none used before), answered by 7B, then selected and probed.
#   GPUS="0 1" bash run_gng_data.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/marie/.ssh/myenv/bin/python}
read -r G1 G2 <<< "${GPUS:-0 1}"
S=data_gng; mkdir -p $S logs out_gng
[ -s $S/stage1.jsonl ] || $PY p0_data.py stage1 --out $S --n-targets 600 --n-partners 40 --seed 2 \
    --exclude data/stage1.jsonl,data_sharp/stage1.jsonl
CUDA_VISIBLE_DEVICES=$G1 $PY p0_data.py answer --inp $S/stage1.jsonl --out $S/stage1_ans.jsonl --device cuda:0 --batch 32
[ -s $S/pairs.jsonl ] || $PY p0_data.py pairs --inp $S/stage1_ans.jsonl --out $S/pairs.jsonl --partners-per-target 4 --templates A,B,C --seed 2
# answer pairs in two halves on two GPUs
n=$(wc -l < $S/pairs.jsonl); h=$(( (n + 1) / 2 ))
head -n $h $S/pairs.jsonl > $S/pairs.h0.jsonl; tail -n +$((h + 1)) $S/pairs.jsonl > $S/pairs.h1.jsonl
CUDA_VISIBLE_DEVICES=$G1 $PY p0_data.py answer --inp $S/pairs.h0.jsonl --out $S/pairs_ans.h0.jsonl --device cuda:0 --batch 32 > logs/gng_ans_h0.log 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES=$G2 $PY p0_data.py answer --inp $S/pairs.h1.jsonl --out $S/pairs_ans.h1.jsonl --device cuda:0 --batch 32 > logs/gng_ans_h1.log 2>&1 &
p2=$!
wait $p1; wait $p2
cat $S/pairs_ans.h0.jsonl $S/pairs_ans.h1.jsonl > $S/pairs_ans.jsonl
$PY p0_data.py law --pairs $S/pairs_ans.jsonl --out out_gng
[ -s $S/probe_set.jsonl ] || $PY p0_data.py select --solo $S/stage1_ans.jsonl --pairs $S/pairs_ans.jsonl --out $S/probe_set.jsonl \
    --partner-only --n-each 600 --n-natural 0 --n-null 0 --n-filler 0 --seed 2
# probe in two shards
grep -v '"null' $S/probe_set.jsonl > $S/items.jsonl
n=$(wc -l < $S/items.jsonl); h=$(( (n + 1) / 2 ))
head -n $h $S/items.jsonl > $S/items.h0.jsonl; tail -n +$((h + 1)) $S/items.jsonl > $S/items.h1.jsonl
CUDA_VISIBLE_DEVICES=$G1 $PY p0_probe.py probe --items $S/items.h0.jsonl --out $S/probe.h0.jsonl --device cuda:0 --chunk 32 > logs/gng_probe_h0.log 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES=$G2 $PY p0_probe.py probe --items $S/items.h1.jsonl --out $S/probe.h1.jsonl --device cuda:0 --chunk 32 > logs/gng_probe_h1.log 2>&1 &
p2=$!
wait $p1; wait $p2
cat $S/probe.h0.jsonl $S/probe.h1.jsonl > $S/probe.jsonl
echo "[gng-data] done $(date)"
