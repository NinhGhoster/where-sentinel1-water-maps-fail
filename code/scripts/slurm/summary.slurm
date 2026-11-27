#!/bin/bash
# The Slurm cluster counterpart of scripts/summary_job.pbs, without describe_heldout.py (it reads
# the Kuro Siwo chips, which are on the PBS cluster; its results/heldout_events.json does not
# change). Since 2026-10-13 the runs come from two clusters, so the summary is made
# from the Mac's copy of every run file, empirical_paper/results/ (in git), synced
# first into $V/summary/results/, float16/ included (the collector reads the eight-band
# harness check from it since 2026-10-14); summary_clean.json is written there and copied back:
#   rsync -a --exclude '.DS_Store' empirical_paper/results/ slurm:/data/gpfs/projects/SLURM_PROJECT/vinuni/summary/results/
#   sbatch scripts/slurm/summary.slurm
#   rsync -a slurm:/data/gpfs/projects/SLURM_PROJECT/vinuni/summary/results/summary_clean.json empirical_paper/results/
# check_collect_usf.py first tests the UrbanSARFloods analysis on made-up runs.
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -J summary
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
CFG=$(job_config results="$V/summary/results")
cd "$V/code"
python scripts/check_collect_usf.py
python scripts/collect_results.py --config "$CFG"
