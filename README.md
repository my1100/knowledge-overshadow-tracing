# Knowledge overshadowing: tracing and self-editing

Knowledge overshadowing is when a salient span in the prompt (another entity, a distractor passage, part of a name)
pulls an LLM to a popular wrong answer even though the model knows the right fact. This repository holds the code for
two strands of work on it:

1. **Tracing** (`tracer_app/`): attributing an overshadowed answer to single prompt tokens with attention
   interventions (key scaling κ, neutral substitution, additive bias), with position controlled.
2. **Self-editing** (`selfedit/`, `musique_edit/`): the model finds the overshadowing span from its own forward pass
   and edits its own attention (or MLP output) so that it answers again without it. Tested on Qwen3.5-27B/9B,
   OLMo-3.1-32B-Instruct, OLMo-3-7B, Mistral-Small-24B and Llama-2-7b-chat, on PopQA, EntityQuestions, HELMET,
   MemoTrap, NQ-Swap and MuSiQue.

Nearly every experiment was pre-registered before it ran. The two logs are
[`selfedit/phase0/PREREG_M3SQ.md`](selfedit/phase0/PREREG_M3SQ.md) and
[`musique_edit/PREREG_MUSIQUE.md`](musique_edit/PREREG_MUSIQUE.md). They give each design, its bars, the outcome and
the scored predictions.

## Write-ups

| doc | covers | code |
|---|---|---|
| [Knowledge Overshadowing Tracing — Project Summary](https://claude.ai/artifact/RaThodaZeBicyFzZ2vSFMH) | token-level attribution, position confound, κ vs substitution vs bias | `tracer_app/` |
| [Self-Editing: Stage 1 and Stage 2 Implementation](https://claude.ai/artifact/3qQXhvfpu4q4mSuPiw4VBf) | every self-editing method from v1 self-read to probe-gated hiding; Qwen3.5 and OLMo results | `selfedit/phase0/` (p2–p51) |
| [Attention Scaling: M3-SQ-W](https://claude.ai/artifact/CiCFF8xGskSBdEd3GoTu5b#5a2d0f10-6e61) | M3-SQ-W procedure, edit variants on the HELMET/shared benchmark, Llama-2 knowledge conflict, all MuSiQue runs | `selfedit/phase0/` (p56–p60), `selfedit/datasets/`, `musique_edit/` |

The docs are claude.ai pages: only people with access to them can open the links.

## Status (2026-12-16)

All numbers come from the docs above. Each has its own report in an `out_*/` folder.

- **Tracing.** Raw attributions are confounded by position. κ and neutral substitution survive a padding test and
  agree with each other; additive bias does neither.
- **Qwen3.5, PopQA / EntityQuestions.** M3-SQ (internal subject check plus a graded attention edit) meets its
  pre-registered criterion on all 8 distractor sets (4 per model), with 0 helpful-context answers broken. It fails
  when the overshadower sits inside the question. M4-fixed (internal decision plus text rewrite) passed fresh set 3.
  Both methods break right answers when the context implies the answer without stating it (M4-fixed: 101 of 280 on the
  27B).
- **OLMo-3.1-32B.** The graded edit does not transfer (9 of 77 fixed). The best edits are licence-gated: the model
  judges, or a residual probe reads, which context units the question licenses, and the rest are hidden or deleted.
  Probe-gated hiding gains +2.62 per 100 over the judge, but every arm stays "in between" (5.6–6.3% of mixed-prompt
  right answers broken, against a 3% bar). Deleting the text weakly dominates hiding it.
- **Attention-scaling variants** (HELMET `borrowed`, `shared`). A fixed α = 0.1 in all layers and heads fixes 4 of 12
  clear `borrowed` items and breaks 0 of 31 controls. `shared` (overshadowing through a shared name token) is unsolved.
- **Llama-2, MemoTrap / NQ-Swap.** M3-SQ-W does not carry over (net −9.3 and −22.3 per 100). Context-aware decoding
  wins (+30.9 and +10.5).
- **MuSiQue, OLMo-3.1-32B.** No attention edit has a positive net once right answers are counted (clause outlier rule:
  23 fixed, 49 broken). The only positive nets come from the model's own step-by-step answer, used alone (+4) or as a
  check an edit must agree with (+2 to +3). A backward question-likelihood arbiter (`m18_olmo_qlik.py`) was queued
  when this snapshot was taken.

## Layout

```
tracer_app/                 Flask token tracer: attributions, SVG plots, contrastive-decoding endpoint
  app.py                      server; model set in app.py (allenai/OLMo-2-1124-7B)
  intervention.py             κ / substitution / bias interventions, all layers
  intervention_notalllayers.py  earlier version: last ~25% of layers only
  templates/index.html
selfedit/
  phase0/                   self-editing pipelines, one script per experiment (p0–p60)
    common.py                 model loading, prompt formatting, answer scoring
    posthoc/                  offline analyses and checks (*.py) with their write-ups (*.md)
    slurm/                    nlpgpu SLURM jobs (p_nlp, 2 x A6000) and env.sh
    slurm_hpg/                HiPerGator versions of the same jobs (partition hpg-b200)
    out_*/                    reports only (*.md, *.txt); per-item outputs are not tracked
    PREREG_M3SQ.md            pre-registration log for everything in phase0
  datasets/                 dev benchmark for the edit variants: borrowed, shared, right (controls)
musique_edit/               MuSiQue attention-edit study on OLMo-3.1-32B-Instruct (m0–m18)
  posthoc/, slurm/, hpg/, out_*/   as in phase0
  *_ids.json                  item splits (pilot, dev, val, test, dropped)
  PREREG_MUSIQUE.md
tools/sync_from_workdirs.sh  refreshes this repo from the working folders on nlpgpu
```

## Script map: `selfedit/phase0`

| scripts | what | doc section (Self-Editing doc unless noted) |
|---|---|---|
| `common.py`, `p0_*.py`, `p1_gonogo.py` | Phase 0 testbed: PopQA overshadowing pairs, label-free attention-scaling probe, voting and verifier follow-ups, go/no-go | — |
| `p2_selfread.py` | v1: Patchscope reads of the model's own residual stream | Versions and status |
| `p3_provenance.py`, `p4_confirm.py`, `p5_context.py`, `p6_grounding.py` | counterfactual-prompt pipeline: D1 provenance gate + full knockout, its confirmatory test, context and grounding checks | Counterfactual-prompt pipeline |
| `p7_internal.py`, `p7_analyze.py` | `Tracer` hooks: exact per-token decomposition of every mixer (softmax attention and Gated DeltaNet); mechanism check | Model internals and hooks |
| `p8_method.py` | method M (internals only) | Stage 1, Stage 2 |
| `p9_icp.py`, `p9_lp.py`, `p10_scale.py` | M2 (internal counterfactual provenance); `Scaler` hooks for graded edits | M, M2 and M3 compared |
| `p11_m3.py`, `p12_m3.py` | M3; `p12_m3.py --subject selfq [--whole] [--protect]` gives M3-SQ, M3-SQ-W and link protection | M3-SQ: full procedure |
| `p13`–`p16` | fresh replication, subject probe, self-query subject, removal vs graded edit | M3-SQ: subject by self-query |
| `p17_baseline.py`, `p18`–`p21`, `p20_report.py` | SQ-rewrite text baseline; confirmation, generality and fresh-set-3 item builders and reports | Text baseline, Confirmation results |
| `posthoc/m4_*.py`, `posthoc/m4fix.py`, `p22_m4_generic.py` | M4 and M4-fixed (scored offline); port to other model families | M4, M4-fixed |
| `p23`–`p25` | three tests of M4's limits: implied context, subject swap, subject transplant | — (PREREG) |
| `p26`–`p35` | gates, intrusion heads, relation check, near-miss set, fresh set 4, licensing probe, probe-guided edit, mixed set, hide-50, re-pointing | — (PREREG) |
| `p36`–`p39` | OLMo-3.1-32B port check, dataset check, detection pilot, prompting baselines | OLMo-3.1-32B: the pipeline does not transfer |
| `p40`–`p42` | new OLMo set; per-name and per-unit licence masks | Licence masks, Unit-level licence mask |
| `p43`–`p46` | fresh EntityQuestions sets, bare-answer guard and deletion, weight-edit check, structured licence claims | Bare-answer guard … through Structured licence claims |
| `p47`–`p51` | licence probe in the answer pass, probe-gated hiding, follow-ups, overshadowing with nothing to delete, localisation | Licence in the answer pass … through Where the licence travels |
| `p52`–`p55`, `p59` | does the model know it is borrowing; HELMET long-context pilot and knowledge check; fresh screens | — (PREREG); `selfedit/datasets/README.md` |
| `p56`–`p58` | M3-SQ-W edit variants, rounds 0–3 (depth, strength, heads, who chooses, cap/log/power/MLP/reader/CD) | Attention Scaling doc: Results, rounds 1–3 |
| `p60_kc.py` | M3-SQ-W vs CAD on Llama-2-7b-chat, MemoTrap and NQ-Swap | Attention Scaling doc: Llama-2 |

## Script map: `musique_edit` (Attention Scaling doc, MuSiQue sections)

| scripts | what |
|---|---|
| `m0_baseline.py`, `m0_olmo.py`, `ko_suitability.py` | baselines (gpt-oss-120b, OLMo-3.1-32B) on the MuSiQue dev pilot; is the set usable |
| `m1_units.py`, `m1_olmo_cause.py`, `m2_judge.py` | clause/phrase units (spaCy); cause labels for wrong answers; LLM-judge review of the labels (OpenRouter) |
| `m2_selfedit.py` | prompt self-editing by gpt-oss-120b, then a rerun |
| `m3_olmo_e2e.py`, `m4_olmo_global.py` | end-to-end M3-SQ-W with edit variants; global influence-weighted edits (options 2 and 3) |
| `m5_olmo_amp.py`, `m6_olmo_target.py` | amplifying overshadowees; targeted clauses |
| `m7`–`m12` | outlier units by two-way reliance; selection × heads × magnitude; option 2 on selected heads; edit strength; amplification variants; entity filter |
| `m13`–`m17` | question boost alone; judge gates; clause outlier rule on right items; question coverage; improved judge gate |
| `m18_olmo_qlik.py` | backward question likelihood as an arbiter between candidate answers (queued at snapshot time) |

## Running

Everything ran as SLURM jobs on the Penn NLP cluster (nlpgpu), submitted from `selfedit/phase0/` or `musique_edit/`.
The 27B and 32B models run in bf16 over two 48 GB A6000s.

```bash
cd selfedit/phase0
mkdir -p logs                                   # every job writes logs/%x-%j.out
source slurm/env.sh                             # sets $PY, PYTHONPATH, HF_HOME; edit ROOT for your machine
OUT=out_confirm SHARD=0 NSHARDS=4 sbatch slurm/confirm_gpu.sbatch   # one shard; runs resume, reports merge shards
sbatch slurm/confirm_report.sbatch

cd ../../musique_edit
mkdir -p logs
sbatch slurm/right_selftest.sbatch              # CPU selftest on a tiny random OLMo-3 before any GPU job
PART=0 NPARTS=4 sbatch slurm/right_edit.sbatch
```

Gotchas:

- Multi-GPU jobs need `#SBATCH --nodes=1`. Otherwise `--gpus=2` can be split across nodes and the sharded model fails
  with "Tensor on device meta".
- vLLM scripts on nlpgpu need `VLLM_USE_FLASHINFER_SAMPLER=0` (set in `env.sh`).
- `Qwen/Qwen3.5-27B` is a `Qwen3_5ForConditionalGeneration` checkpoint; `AutoModelForCausalLM` loads it text-only.
- The `Tracer` hooks in `p7_internal.py` cover Qwen3.5, OLMo and Llama; other families need new hooks.

**Paths are hardcoded.** The code ran on three machines, and scripts assume one of these roots:

- `/mnt/nlpgpu-io1/data/mariey` (nlpgpu): the `slurm/` folders and their `env.sh`.
- `/blue/schroedern/mariey.upenn` (HiPerGator): `slurm_hpg/` and `hpg/`; data paths in `p41`, `p54`, `p59`, `p60`
  and the `selfedit/datasets` builders; the `SELFEDIT_PHASE0` default in `musique_edit`.
- `/home/marie/.ssh` (an older server): the `run_*.sh` drivers, `p0_data.py`, a few posthoc scripts, and the
  `HF_HOME` default in `common.py`, which `env.sh` overrides.

`musique_edit` finds phase0 through the `SELFEDIT_PHASE0` variable. Keep the three folders in their relative layout
(`selfedit/phase0`, `selfedit/datasets`, `musique_edit`).

Models used: `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.5-9B`, `allenai/Olmo-3.1-32B-Instruct`, `allenai/Olmo-3-7B-Instruct`,
`mistralai/Mistral-Small-24B-Instruct-2501`, Llama-2-7b-chat-hf, `allenai/OLMo-2-1124-7B` (tracer), and
`openai/gpt-oss-120b` (MuSiQue baselines). The MuSiQue label review (`m2_judge.py`) reads an OpenRouter key from
`~/.config/openrouter/key`. No key is stored in this repo.

## Not in this repo

- **Model outputs.** Per-item `*.jsonl`, `*.npz` and `*.pt` files in `out_*/` (about 4.4 GB for phase0) stay on the
  cluster. The reports that summarise them are tracked.
- **Raw data.** PopQA (`popQA.tsv`), EntityQuestions (`princeton-nlp`), MuSiQue-Ans v1.0 dev, HELMET, CounterFact,
  MemoTrap and NQ-Swap, plus built item files under `selfedit/phase0/data*/` and `musique_edit/units_*.jsonl`
  (rebuild with `m1_units.py`). The curated dev benchmark in `selfedit/datasets/` (`borrowed`, `shared`, `right`) is
  included. Its `borrowed` review labels were assigned by Claude and no person has checked them.
- **Pre-patch copies.** `*.bak*` versions of scripts and pre-registrations stay on the cluster.
- **Missing from the nlpgpu drive.** The tracing doc's research scripts (`hidden_tracer_v7.py`,
  `overshadow_relative.py`, `rhythm_analysis.py`) and its hidden-state reports. Also the HiPerGator folders that some
  scripts read: `attnscale/` (mid-depth reliance report), `helmet_src/`, `kc_src/`, `ngss/`.
- **License.** None chosen yet.

## Updating this snapshot

```bash
SRC=/mnt/nlpgpu-io1/data/mariey bash tools/sync_from_workdirs.sh   # adds and updates, never deletes
git status && git add -A && git commit -m "Sync from working folders"
```
