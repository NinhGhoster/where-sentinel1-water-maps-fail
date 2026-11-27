# Sourced by every Slurm cluster job, the counterpart
# of scripts/env.sh on the PBS cluster:
#   source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
#
# Puts the Slurm cluster environment (scripts/slurm/build_env.slurm) first on PATH and
# gives the job a folder on the node-local disk, removed when the job ends. The Slurm cluster's
# A100 nodes run NVIDIA driver 570 (CUDA 12.8), too old for the CUDA 13 build of
# PyTorch in the PBS cluster environment, so this one holds the same pinned versions with
# PyTorch 2.12.1 and torchvision 0.27.1 built for CUDA 12.6. The pretrained encoders
# are the files the PBS cluster jobs load, copied to $TORCH_HOME.
#
#   U=$(unpack_usf)           UrbanSARFloods training archive -> node-local disk
#   G=$(unpack_dfc)           Copernicus-Bench DFC2020 archive -> node-local disk
#   F=$(unpack_flood_s1)      Copernicus-Bench flood_s1 (Kuro Siwo) archive -> node-local disk
#   CFG=$(job_config urbansarfloods=$U)
#                             a copy of configs/config.yaml with those paths.* replaced
set -eo pipefail
V=/data/gpfs/projects/SLURM_PROJECT/vinuni
JOBTMP="${TMPDIR:-/tmp}/vinuni_${SLURM_JOB_ID:?env.sh: not inside a Slurm job}"
mkdir -p "$JOBTMP"
trap 'rm -rf "$JOBTMP"' EXIT
export PATH="$V/env/py311/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$JOBTMP/mpl" TMPDIR="$JOBTMP" TORCH_HOME="$V/torch_cache"
python -c "import sys; assert sys.prefix == '$V/env/py311', sys.prefix; print('python', sys.version.split()[0], 'from', sys.prefix)"

unpack_usf() {
  local D="$V/data/urbansarfloods" U="$JOBTMP/usf" lst
  if [ ! -e "$U/urban_sar_floods" ]; then
    mkdir -p "$U/archive"
    tar -I pigz -xf "$D/urban_sar_floods.tar.gz" -C "$U/archive"
    lst=$(find "$U/archive" -maxdepth 4 -name Train_dataset.txt | head -1)
    if [ -z "$lst" ]; then
      echo "unpack_usf: no Train_dataset.txt in the archive; see $D/archive_listing.txt" >&2
      return 1
    fi
    ln -s "$(dirname "$lst")" "$U/urban_sar_floods"
    ln -s "$D/testing_case_orig" "$U/testing_case_orig"
  fi
  echo "$U"
}

unpack_dfc() {
  local D="$V/data/copernicus_dfc" G="$JOBTMP/dfc"
  if [ ! -d "$G/dfc2020_s1s2" ]; then
    mkdir -p "$G"
    unzip -q "$D/dfc2020.zip" -d "$G"
  fi
  if [ ! -d "$G/dfc2020_s1s2" ]; then
    echo "unpack_dfc: dfc2020.zip did not unpack to dfc2020_s1s2/" >&2
    return 1
  fi
  echo "$G"
}

unpack_flood_s1() {
  local D="$V/data/copernicus_flood" F="$JOBTMP/cf"
  if [ ! -d "$F/flood_s1" ]; then
    mkdir -p "$F"
    unzip -q "$D/flood_s1.zip" -d "$F"
  fi
  if [ ! -f "$F/flood_s1/grid_dict_test.json" ]; then
    echo "unpack_flood_s1: flood_s1.zip did not unpack to flood_s1/grid_dict_*.json" >&2
    return 1
  fi
  cp "$D/ood_split.json" "$F/"
  echo "$F"
}

job_config() {
  local out="$JOBTMP/config.yaml" kv k v
  cp "$V/code/configs/config.yaml" "$out"
  for kv in "$@"; do
    k="${kv%%=*}"
    v="${kv#*=}"
    sed -i -E "s|^(  $k:[[:space:]]+)[^[:space:]]+|\1$v|" "$out"
    if ! grep -q -E "^  $k:[[:space:]]+$v([[:space:]]|$)" "$out"; then
      echo "job_config: no paths.$k in the config" >&2
      return 1
    fi
  done
  echo "$out"
}
