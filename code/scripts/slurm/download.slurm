#!/bin/bash
# UrbanSARFloods onto the Slurm cluster: runs scripts/download_urbansarfloods.pbs (the PBS cluster
# download: the same pinned commit, every large file checked against the same
# SHA-256) with the destination on the Slurm cluster's project storage. The Slurm cluster's compute
# nodes have internet.
#   sbatch scripts/slurm/download.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 10:00:00
#SBATCH -J usf_dl
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
set -eo pipefail
V=/data/gpfs/projects/SLURM_PROJECT/vinuni
D="$V/data/urbansarfloods" bash "$V/code/scripts/download_urbansarfloods.pbs"
