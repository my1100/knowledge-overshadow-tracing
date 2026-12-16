#!/usr/bin/env bash
# Follow-ups to Phase 0, in order: A consistency voting, B same-model verifier,
# C sharper testbed (partner-answer errors only) with probe + A + B rerun.
# Needs the Phase 0 outputs in data/. Resumable: each stage skips finished work.
#   CUDA_VISIBLE_DEVICES=0 DEV=cuda:0 bash run_followups.sh > logs/followups.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/marie/.ssh/myenv/bin/python}
DEV=${DEV:-cuda:0}
BATCH=${BATCH:-32}
mkdir -p logs
echo "[followups] start $(date) DEV=$DEV"

# ---- A: consistency voting (Phase 0 probe set)
$PY p0_vote.py run --probe data/probe.jsonl --out data/vote.jsonl --device "$DEV"
$PY p0_vote.py analyze --vote data/vote.jsonl --pairs data/pairs_ans.jsonl --stage1 data/stage1_ans.jsonl --out out_vote > /dev/null

# ---- B: same model as verifier
$PY p0_verify.py run --vote data/vote.jsonl --out data/verify.jsonl --device "$DEV"
$PY p0_verify.py analyze --verify data/verify.jsonl --vote data/vote.jsonl --pairs data/pairs_ans.jsonl --stage1 data/stage1_ans.jsonl --out out_verify > /dev/null

# ---- C: sharper testbed
S=data_sharp
mkdir -p $S
[ -s $S/stage1.jsonl ] || $PY p0_data.py stage1 --out $S --n-targets 400 --n-partners 40 --seed 1
$PY p0_data.py answer --inp $S/stage1.jsonl --out $S/stage1_ans.jsonl --device "$DEV" --batch "$BATCH"
[ -s $S/pairs.jsonl ] || $PY p0_data.py pairs --inp $S/stage1_ans.jsonl --out $S/pairs.jsonl --partners-per-target 4 --templates A,B,C --seed 1
$PY p0_data.py answer --inp $S/pairs.jsonl --out $S/pairs_ans.jsonl --device "$DEV" --batch "$BATCH"
$PY p0_data.py law --pairs $S/pairs_ans.jsonl --out out_sharp > /dev/null
[ -s $S/probe_set.jsonl ] || $PY p0_data.py select --solo $S/stage1_ans.jsonl --pairs $S/pairs_ans.jsonl --out $S/probe_set.jsonl \
    --partner-only --n-each 200 --n-natural 0 --n-null 0 --n-filler 150 --seed 1
$PY p0_probe.py probe --items $S/probe_set.jsonl --out $S/probe.jsonl --device "$DEV" --chunk 32
$PY p0_analyze.py --probe $S/probe.jsonl --pairs $S/pairs_ans.jsonl --out out_sharp/probe_mild --pair mild --pi-partner > /dev/null
$PY p0_probe.py edit --probe $S/probe.jsonl --edits out_sharp/probe_mild/edits.jsonl --out out_sharp/probe_mild/edits_res.jsonl --device "$DEV"
$PY p0_analyze.py --probe $S/probe.jsonl --pairs $S/pairs_ans.jsonl --out out_sharp/probe_mild --pair mild --pi-partner > /dev/null
$PY p0_vote.py run --probe $S/probe.jsonl --out $S/vote.jsonl --device "$DEV"
$PY p0_vote.py analyze --vote $S/vote.jsonl --pairs $S/pairs_ans.jsonl --stage1 $S/stage1_ans.jsonl --out out_sharp/vote --pi-partner > /dev/null
$PY p0_verify.py run --vote $S/vote.jsonl --out $S/verify.jsonl --device "$DEV"
$PY p0_verify.py analyze --verify $S/verify.jsonl --vote $S/vote.jsonl --pairs $S/pairs_ans.jsonl --stage1 $S/stage1_ans.jsonl --out out_sharp/verify --pi-partner > /dev/null
echo "[followups] done $(date)"
echo "reports: out_vote/report.md out_verify/report.md out_sharp/law.md out_sharp/probe_mild/report.md out_sharp/vote/report.md out_sharp/verify/report.md"
