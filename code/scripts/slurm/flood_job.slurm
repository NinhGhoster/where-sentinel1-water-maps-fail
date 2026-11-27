#!/bin/bash
# The Slurm cluster counterpart of scripts/pbs_job.pbs for the Kuro Siwo tasks (cb_flood_id by
# default): train one network, choose the epoch on validation chips and score it once on
# test chips (test_scores in results/<model>_<data>_s<seed>.json). The in-distribution
# runs of seeds 1 and 2 (five networks each) run here on L40S GPUs, in bfloat16
# (PREREGISTRATION.md, amendment of 2026-10-14 and its note of that evening); seed 0
# ran on the PBS cluster's H200 in float16, where a run took 23 to 48 minutes.
#   sbatch -J id_base_1 --export=ALL,MODEL=baseline_unet,SEED=1 scripts/slurm/flood_job.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J flood
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
F=$(unpack_flood_s1)
CFG=$(job_config flood_s1="$F")
cd "$V/code"
python src/train.py --config "$CFG" --model "${MODEL:?set MODEL}" --data "${DATA:-cb_flood_id}" --seed "${SEED:-0}"
