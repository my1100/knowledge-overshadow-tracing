#!/usr/bin/env bash
# Go/no-go experiment on a fresh sharp testbed. Uses GPUs 0-3 (never GPU 4). Resumable.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/marie/.ssh/myenv/bin/python}
export HF_HOME=/home/marie/.ssh/hf_cache HF_HUB_OFFLINE=1
S=data_gng; O=out_gng; mkdir -p $S $O logs
echo "[gng] start $(date)"
[ -s $S/stage1.jsonl ] || $PY p0_data.py stage1 --out $S --n-targets 2000 --n-partners 40 --seed 2 \
    --exclude data/stage1.jsonl,data_sharp/stage1.jsonl
CUDA_VISIBLE_DEVICES=0 $PY p0_data.py answer --inp $S/stage1.jsonl --out $S/stage1_ans.jsonl --device cuda:0 --batch 32
[ -s $S/pairs.jsonl ] || $PY p0_data.py pairs --inp $S/stage1_ans.jsonl --out $S/pairs.jsonl --partners-per-target 8 --templates A,B,C --seed 2
# answer pairs in 4 shards
for i in 0 1 2 3; do awk -v i=$i 'NR % 4 == i' $S/pairs.jsonl > $S/pairs.q$i.jsonl; done
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i $PY p0_data.py answer --inp $S/pairs.q$i.jsonl --out $S/pairs_ans.q$i.jsonl --device cuda:0 --batch 32 > logs/gng_ans_q$i.log 2>&1 &
done
wait
cat $S/pairs_ans.q{0,1,2,3}.jsonl > $S/pairs_ans.jsonl
$PY p0_data.py law --pairs $S/pairs_ans.jsonl --out $O
[ -s $S/items.jsonl ] || $PY p1_gonogo.py select --pairs $S/pairs_ans.jsonl --out $S/items.jsonl
# probe in 4 shards
for i in 0 1 2 3; do awk -v i=$i 'NR % 4 == i' $S/items.jsonl > $S/items.q$i.jsonl; done
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i $PY p0_probe.py probe --items $S/items.q$i.jsonl --out $S/probe.q$i.jsonl --device cuda:0 --chunk 32 > logs/gng_probe_q$i.log 2>&1 &
done
wait
cat $S/probe.q{0,1,2,3}.jsonl > $S/probe.jsonl
echo "[gng] probe done $(date)"
# answers under every method on GPU 0; OLMo-3.1-32B agent judge on GPUs 1-3 (was Qwen3.5-27B; switched 2026-12-04); then 7B self-judge on GPU 0
( CUDA_VISIBLE_DEVICES=0 $PY p1_gonogo.py gen --items $S/items.jsonl --probe $S/probe.jsonl --out $S/gen.jsonl > logs/gng_gen.log 2>&1 &&
  CUDA_VISIBLE_DEVICES=0 $PY p1_gonogo.py judge --model allenai/OLMo-2-1124-7B-Instruct --items $S/items.jsonl --probe $S/probe.jsonl \
      --out $S/judge7.jsonl > logs/gng_judge7.log 2>&1 ) &
pg=$!
CUDA_VISIBLE_DEVICES=1,2,3 $PY p1_gonogo.py judge --model allenai/Olmo-3.1-32B-Instruct --multi-gpu --items $S/items.jsonl --probe $S/probe.jsonl \
    --out $S/judge32.jsonl > logs/gng_judge32.log 2>&1 &
pj=$!
wait $pg; wait $pj
$PY p1_gonogo.py analyze --gen $S/gen.jsonl --pairs $S/pairs_ans.jsonl --judge27 $S/judge32.jsonl --judge7 $S/judge7.jsonl --out $O > /dev/null
echo "[gng] done $(date)"
