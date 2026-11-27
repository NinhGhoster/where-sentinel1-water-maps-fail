#!/bin/bash
# The Slurm cluster counterpart of scripts/pbs_job.pbs for the DFC2020 replication (cb_dfc):
# train one network, choose the epoch on DFC2020's validation chips and score it once
# on its test chips (test_scores in results/<model>_cb_dfc_s<seed>.json). All twelve
# DFC2020 runs (four networks, seeds 0 to 2) run here on L40S GPUs, in bfloat16
# (PREREGISTRATION.md, amendment of 2026-10-13); on the PBS cluster's H200 a float16 run took
# 11 to 67 minutes.
#   sbatch -J dfc_base_0 --export=ALL,MODEL=baseline_unet,SEED=0 scripts/slurm/dfc_job.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J dfc
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
G=$(unpack_dfc)
CFG=$(job_config dfc="$G")
cd "$V/code"
python src/train.py --config "$CFG" --model "${MODEL:?set MODEL}" --data cb_dfc --seed "${SEED:-0}"
