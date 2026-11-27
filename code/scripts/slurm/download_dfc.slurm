#!/bin/bash
# Copernicus-Bench DFC2020 onto the Slurm cluster: runs scripts/download_dfc2020.pbs (the PBS cluster
# download: the archive torchgeo 0.8.1 downloads, from the same pinned commit, checked
# against the same MD5) with the destination on the Slurm cluster's project storage. The
# DFC2020 runs moved to the Slurm cluster on 2026-10-13 (PREREGISTRATION.md, amendment of that
# day). The Slurm cluster's compute nodes have internet.
#   sbatch scripts/slurm/download_dfc.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH -J dfc_dl
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
set -eo pipefail
V=/data/gpfs/projects/SLURM_PROJECT/vinuni
D="$V/data/copernicus_dfc" bash "$V/code/scripts/download_dfc2020.pbs"
