#!/bin/bash
# Diagnostic, not a run of the study: how close each checkpoint's activations come to
# the float16 limit (scripts/diag_activation_range.py). The checkpoints are copied to
# the node first, so a run that is still writing its best checkpoint is not read
# half-written. CKPTS lists model:file pairs, the files under code/results/.
#   sbatch --export=ALL,CKPTS="scalematched_unet:float16/scalematched_unet_urbansarfloods_s2_best.pt" scripts/slurm/diag_range.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p gpu-a100-mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -J diagrange
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
U=$(unpack_usf)
CFG=$(job_config urbansarfloods="$U")
cd "$V/code"
args=()
for kv in ${CKPTS:?list the checkpoints as model:file}; do
  cp "results/${kv#*:}" "$JOBTMP/"
  args+=("${kv%%:*}:$JOBTMP/$(basename "${kv#*:}")")
done
python scripts/diag_activation_range.py --config "$CFG" --chips 400 "${args[@]}"
