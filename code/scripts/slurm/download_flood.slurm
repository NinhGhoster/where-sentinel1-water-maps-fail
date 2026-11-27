#!/bin/bash
# Copernicus-Bench flood_s1 (Kuro Siwo) onto the Slurm cluster: runs scripts/download_flood_s1.pbs
# (the PBS cluster download: the archive torchgeo 0.8.1 downloads, from the same pinned commit,
# checked against the same MD5) with the destination on the Slurm cluster's project storage. The
# in-distribution runs of seeds 1 and 2 moved here on 2026-10-14, when the PBS cluster's GPU queue
# had not started them in two hours (PREREGISTRATION.md, note of that evening). The event
# split (ood_split.json) is copied from the Mac's backup, empirical_paper/code/data/.
#   sbatch scripts/slurm/download_flood.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -J flood_dl
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
set -eo pipefail
V=/data/gpfs/projects/SLURM_PROJECT/vinuni
D="$V/data/copernicus_flood" bash "$V/code/scripts/download_flood_s1.pbs"
