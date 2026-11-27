#!/bin/bash
# The Slurm cluster counterpart of scripts/urban_job.pbs: train one model on UrbanSARFloods,
# then score it on the four test scenes, on an A100 (80 GB); seed 2 runs on an L40S
# (48 GB), each seed on one GPU type (PREREGISTRATION.md, amendments of 2026-10-13).
#   sbatch --export=ALL,MODEL=foundation_fullft,SEED=1 scripts/slurm/urban_job.slurm
#   sbatch -p gpu-l40s --export=ALL,MODEL=foundation_fullft,SEED=2 scripts/slurm/urban_job.slurm
# The training archive is unpacked into node-local disk (scripts/slurm/env.sh); the
# test scenes are read from project storage. Writes results/<model>_<data>_s<seed>.json
# (training) and ..._test.json (test scenes). An A100 is slower than the PBS cluster's H200, on
# which a cached two-band epoch took 97 s (baseline) to 175 s (size control), hence
# the long walltime; early stopping usually ends a run sooner.
#SBATCH -A SLURM_PROJECT
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 24:00:00
#SBATCH -J usf
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
U=$(unpack_usf)
CFG=$(job_config urbansarfloods="$U")
cd "$V/code"
python scripts/smoke_test.py | tail -3                 # the reader, the band mapping and the no-data rule
DATA="${DATA:-urbansarfloods}"
python src/train.py --config "$CFG" --model "$MODEL" --data "$DATA" --seed "${SEED:-0}" ${EPOCHS:+--epochs $EPOCHS}
python scripts/eval_urbansarfloods.py --config "$CFG" --model "$MODEL" --data "$DATA" --seed "${SEED:-0}"
