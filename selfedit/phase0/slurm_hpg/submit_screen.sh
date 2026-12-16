#!/bin/bash
# Overshadowing screen (PREREG_M3SQ.md, 2026-12-12): submit the whole chain. Run from selfedit/phase0.
# fetch (CPU) -> prep (CPU) -> vLLM (GPU) -> cands (CPU) -> HF tests, 2 parts (GPU) -> report (CPU)
set -euo pipefail
jf=$(cd /blue/schroedern/mariey.upenn/helmet_src && sbatch --parsable screen_fetch.sbatch)
jp=$(sbatch --parsable --dependency=afterok:$jf slurm_hpg/screen_prep.sbatch)
jv=$(sbatch --parsable --dependency=afterok:$jp slurm_hpg/screen_vllm.sbatch)
jc=$(sbatch --parsable --dependency=afterok:$jv slurm_hpg/screen_cands.sbatch)
jt0=$(sbatch --parsable --dependency=afterok:$jc --export=ALL,PART=0,NPARTS=2 slurm_hpg/screen_test.sbatch)
jt1=$(sbatch --parsable --dependency=afterok:$jc --export=ALL,PART=1,NPARTS=2 slurm_hpg/screen_test.sbatch)
jr=$(sbatch --parsable --dependency=afterany:$jt0:$jt1 slurm_hpg/screen_report.sbatch)
echo "fetch $jf -> prep $jp -> vllm $jv -> cands $jc -> test $jt0 $jt1 -> report $jr"
