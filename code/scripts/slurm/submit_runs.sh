#!/bin/bash
# Submit the bfloat16 runs on the Slurm cluster (PREREGISTRATION.md, amendments of 2026-10-13):
#   UrbanSARFloods, two bands: five networks with seed 1 on A100 and with seeds 0 and 2 on L40S;
#   DFC2020: four networks with seeds 0 to 2 on L40S, after the DFC2020 download.
# Seed 0 of UrbanSARFloods was first queued on the PBS cluster (scripts/urban_job.pbs); it moved here
# on the night of 2026-10-13, when the PBS cluster's H200 queue had not started it in ten hours.
# Run from /data/gpfs/projects/SLURM_PROJECT/vinuni/logs so that the job IDs go into submitted.txt.
#   bash ../code/scripts/slurm/submit_runs.sh                   # prints the sbatch commands
#   bash ../code/scripts/slurm/submit_runs.sh --go <dl_job>     # submits seeds 1 and 2 and DFC2020, after job <dl_job>
#   bash ../code/scripts/slurm/submit_runs.sh --go-seed0        # submits the five seed-0 two-band runs
#   bash ../code/scripts/slurm/submit_runs.sh --print-eight     # prints the 15 eight-band runs (H4)
#   bash ../code/scripts/slurm/submit_runs.sh --go-eight        # submits them: seeds 0 and 2 on L40S, seed 1 on
#                                                                 # A100, as the two-band runs (amendment of 2026-10-14)
J=/data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm
short() {
  case "$1" in
    baseline_unet) echo base ;; scalematched_unet) echo scale ;; control_scratch) echo ctrl ;;
    foundation_fullft) echo moco ;; foundation_lora) echo lora ;;
  esac
}
run() {   # run <job name> <sbatch arguments>
  if [ "$GO" = 1 ]; then echo "$(date '+%F %T') $(sbatch "${@:2}") $1" | tee -a submitted.txt; else echo "sbatch ${*:2}"; fi
}
GO=0; case "$1" in --go|--go-seed0|--go-eight) GO=1 ;; esac
DEP=""; [ "$1" = --go ] && [ -n "$2" ] && DEP="--dependency=afterok:$2"
if [ "$1" = --go-eight ] || [ "$1" = --print-eight ]; then
  for m in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora; do
    for s in 0 1 2; do
      p=gpu-l40s; [ "$s" = 1 ] && p=gpu-a100
      run "u8_$(short $m)_$s" -p $p -J "u8_$(short $m)_$s" --export=ALL,MODEL=$m,SEED=$s,DATA=urbansarfloods_all $J/urban_job.slurm
    done
  done
  exit 0
fi
for m in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora; do
  [ "$1" = --go ] || run "u2_$(short $m)_0" -p gpu-l40s -J "u2_$(short $m)_0" --export=ALL,MODEL=$m,SEED=0 $J/urban_job.slurm
  [ "$1" = --go-seed0 ] && continue
  run "u2_$(short $m)_1" -J "u2_$(short $m)_1" --export=ALL,MODEL=$m,SEED=1 $J/urban_job.slurm
  run "u2_$(short $m)_2" -p gpu-l40s -J "u2_$(short $m)_2" --export=ALL,MODEL=$m,SEED=2 $J/urban_job.slurm
done
[ "$1" = --go-seed0 ] && exit 0
for m in baseline_unet scalematched_unet control_scratch foundation_fullft; do
  for s in 0 1 2; do
    run "dfc_$(short $m)_$s" $DEP -J "dfc_$(short $m)_$s" --export=ALL,MODEL=$m,SEED=$s $J/dfc_job.slurm
  done
done
