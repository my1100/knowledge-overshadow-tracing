#!/usr/bin/env bash
# Copy the tracked parts of the working folders on nlpgpu into this repo.
#
#   SRC=/mnt/nlpgpu-io1/data/mariey bash tools/sync_from_workdirs.sh
#
# Copies code, pre-registrations, SLURM files, reports (*.md / *.txt) and the small dev benchmark.
# Leaves out model outputs (*.jsonl, *.npz, *.pt), raw datasets, model caches, logs, job-id lists
# and *.bak* copies. Only adds or updates files here, never deletes them: run `git status` afterwards.
set -euo pipefail

SRC=${SRC:-/mnt/nlpgpu-io1/data/mariey}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
RS="rsync -a --prune-empty-dirs"
COMMON_EX=(--exclude='__pycache__/' --exclude='*.pyc' --exclude='*.bak*' --exclude='logs/'
           --exclude='jobs*.txt' --exclude='*.err')

# 1. Token tracer app (Flask). selfedit/tracer_app_v6 is canonical: its intervention.py applies kappa
#    in all layers; intervention_notalllayers.py is the earlier last-25%-of-layers version
#    (identical to the copy in $SRC/tracer_app_v6).
mkdir -p "$REPO/tracer_app"
$RS "${COMMON_EX[@]}" "$SRC/selfedit/tracer_app_v6/" "$REPO/tracer_app/"

# 2. Self-editing pipeline (Qwen3.5 / OLMo / Llama-2): selfedit/phase0
mkdir -p "$REPO/selfedit/phase0"
$RS --max-size=1m "${COMMON_EX[@]}" \
    --exclude='/data*/' --exclude='/smoke*/' --exclude='*.zip' \
    --include='/*.py' --include='/*.sh' --include='/PREREG_M3SQ.md' \
    --include='/posthoc/' --include='/posthoc/*.py' --include='/posthoc/*.md' \
    --include='/slurm/***' --include='/slurm_hpg/***' \
    --include='/out_*/' --include='/out_*/**/' --include='/out_*/**.md' --include='/out_*/**.txt' \
    --exclude='*' \
    "$SRC/selfedit/phase0/" "$REPO/selfedit/phase0/"

# 3. Dev benchmark (borrowed / shared / right) and its build scripts: selfedit/datasets
mkdir -p "$REPO/selfedit/datasets"
$RS "${COMMON_EX[@]}" --exclude='data_dl/' \
    --include='*/' \
    --include='*.py' --include='*.md' --include='*.sbatch' \
    --include='/borrowed/borrowed.jsonl' --include='/shared/shared.jsonl' --include='/right/right.jsonl' \
    --exclude='*' \
    "$SRC/selfedit/datasets/" "$REPO/selfedit/datasets/"

# 4. MuSiQue attention-edit study (OLMo-3.1-32B): musique_edit
mkdir -p "$REPO/musique_edit"
$RS --max-size=1m "${COMMON_EX[@]}" \
    --exclude='/data_dl/' \
    --include='/*.py' --include='/PREREG_MUSIQUE.md' --include='/*_ids.json' --include='/units_*_stats.md' \
    --include='/posthoc/' --include='/posthoc/*.py' --include='/posthoc/*.md' \
    --include='/slurm/***' --include='/hpg/***' \
    --include='/out_*/' --include='/out_*/**/' --include='/out_*/**.md' --include='/out_*/**.txt' \
    --exclude='*' \
    "$SRC/musique_edit/" "$REPO/musique_edit/"

echo "synced into $REPO"
du -sh "$REPO"/{tracer_app,selfedit/phase0,selfedit/datasets,musique_edit}
