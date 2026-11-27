# Sourced by every PBS job (not run on its own):
#   source /scratch/PBS_PROJECT/PBS_USER/vinuni/code/scripts/env.sh
#
# Unpacks the frozen Python environment (scripts/build_env.pbs) into the job's
# node-local disk and puts it first on PATH. Nothing is unpacked on /scratch:
# project PBS_PROJECT is close to its file-count quota, so datasets stay
# packed there too and are unpacked by the functions below, inside the job.
#
#   U=$(unpack_usf)           UrbanSARFloods training archive -> $PBS_JOBFS/usf
#   F=$(unpack_flood_s1)      Copernicus-Bench flood_s1 archive -> $PBS_JOBFS/cf
#   G=$(unpack_dfc)           Copernicus-Bench DFC2020 archive -> $PBS_JOBFS/dfc
#   CFG=$(job_config flood_s1=$F urbansarfloods=$U)
#                             a copy of configs/config.yaml with those paths.* replaced
set -eo pipefail
module load python3/3.11.7
V=/scratch/PBS_PROJECT/PBS_USER/vinuni
ENV_TAR="${ENV_TAR:-$V/env/venv_2026-10-11.tar}"
if [ -z "$PBS_JOBFS" ]; then
  echo "env.sh: this job has no node-local disk; request -l jobfs" >&2
  exit 1
fi
[ -x "$PBS_JOBFS/venv/bin/python" ] || tar -xf "$ENV_TAR" -C "$PBS_JOBFS"
export PATH="$PBS_JOBFS/venv/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PBS_JOBFS/mpl" TMPDIR="$PBS_JOBFS"
python -c "import sys; assert sys.prefix.startswith('$PBS_JOBFS'), sys.prefix; print('python', sys.version.split()[0], 'from', sys.prefix)"

unpack_usf() {
  local D="$V/data/urbansarfloods" U="$PBS_JOBFS/usf" lst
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

unpack_flood_s1() {
  local D="$V/data/copernicus_flood" F="$PBS_JOBFS/cf"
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

unpack_dfc() {
  local D="$V/data/copernicus_dfc" G="$PBS_JOBFS/dfc"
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

job_config() {
  local out="$PBS_JOBFS/config.yaml" kv k v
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
