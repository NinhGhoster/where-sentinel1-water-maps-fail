#!/bin/bash
# Build the Python environment of the Slurm cluster jobs (scripts/slurm/env.sh), once:
# Python 3.11.7 (conda-forge, by micromamba) with the versions pinned in
# requirements-pbs.txt, except PyTorch 2.12.1 and torchvision 0.27.1, which are the
# CUDA 12.6 builds (download.pytorch.org) with the CUDA libraries and Triton they
# require: the driver of the Slurm cluster's A100 nodes (570, CUDA 12.8) cannot run the CUDA 13
# builds of the PBS cluster environment. Every other package must install at its PBS cluster
# version, or the job fails. A CPU partition: the Slurm cluster's compute nodes have internet.
#   sbatch scripts/slurm/build_env.slurm
# Writes env/py311 and env/py311_freeze.txt; scripts/slurm/check_gpu.slurm then
# checks the environment on a GPU.
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -J buildenv
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
set -eo pipefail
V=/data/gpfs/projects/SLURM_PROJECT/vinuni
E=$V/env/py311
CUDA_BUILDS='^(torch|torchvision|triton|cuda-[a-z]+|nvidia-[a-z0-9-]+)=='
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
export MAMBA_ROOT_PREFIX=$V/env/mamba PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 TMPDIR=$T
if [ -e "$E" ]; then
  echo "build_env: $E exists; remove it first" >&2
  exit 1
fi
~/micromamba-bin/micromamba create --yes --quiet -p "$E" -c conda-forge --override-channels python=3.11.7
P=$E/bin/python
$P -m pip install --quiet pip==26.1.2
grep -v -E "$CUDA_BUILDS" "$V/code/requirements-pbs.txt" > "$T/common.txt"
$P -m pip install --quiet --no-deps -r "$T/common.txt"
$P -m pip install --quiet --index-url https://download.pytorch.org/whl/cu126 torch==2.12.1+cu126 torchvision==0.27.1+cu126
$P -m pip check || echo "pip check reported the above (the PBS cluster set was installed the same way)"
$P -m pip freeze > "$E"_freeze.txt

norm() { awk -F'==' 'NF == 2 {n = tolower($1); gsub(/[_.]/, "-", n); print n "==" $2}' "$1" | sort; }
grep '==' "$T/common.txt" > "$T/want.txt"
norm "$T/want.txt" > "$T/want.norm"
norm "$E"_freeze.txt > "$T/have.norm"
off=$(comm -23 "$T/want.norm" "$T/have.norm")
if [ -n "$off" ]; then
  echo "build_env: not at their PBS cluster versions:" >&2
  echo "$off" >&2
  exit 1
fi
echo "build_env: all $(wc -l < "$T/want.txt") pinned packages other than the CUDA builds are at their PBS cluster versions"
echo "build_env: the CUDA builds here:"
grep -i -E "$CUDA_BUILDS" "$E"_freeze.txt
$P -c "import numpy, peft, rasterio, segmentation_models_pytorch, timm, torch, torchgeo, torchvision; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'imports ok')"
