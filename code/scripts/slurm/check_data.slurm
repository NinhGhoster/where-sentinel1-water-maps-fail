#!/bin/bash
# Check the UrbanSARFloods files on the Slurm cluster before any run there: unpack the training
# archive as every run will (scripts/slurm/env.sh) and compare 64 validation chips
# served from memory with the same chips read from the files (check_usf_cache.py).
#   sbatch --dependency=afterok:<download job>:<build_env job> scripts/slurm/check_data.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J checkdata
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
U=$(unpack_usf)
CFG=$(job_config urbansarfloods="$U")
cd "$V/code"
python scripts/check_usf_cache.py --config "$CFG"
