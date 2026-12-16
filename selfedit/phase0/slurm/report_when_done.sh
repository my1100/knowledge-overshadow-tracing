#!/bin/bash
# usage: slurm/report_when_done.sh JOBIDS RESULTS BASELINE TITLE OUT   (waits on the login node, report runs via srun)
cd /mnt/nlpgpu-io1/data/mariey/selfedit/phase0
until [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; do sleep 120; done
sacct -X -j "$1" -o JobID,JobName%14,State,Elapsed | grep -v COMPLETED
source slurm/env.sh
srun -p interactive -n 1 --mem=16G -t 30 $PY p20_report.py --results "$2" --baseline "$3" --title "$4" --out "$5" 2>&1 | grep -v "cpu-bind\|RuntimeWarning\|_nanquantile\|return _nan"
