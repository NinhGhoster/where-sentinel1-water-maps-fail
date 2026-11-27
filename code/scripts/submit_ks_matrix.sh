#!/bin/bash
# The 36 Kuro Siwo runs, retrained with the invalid pixels (reference value 3) ignored
# (PREREGISTRATION.md, decision of 2026-11-16): scripts/pbs_job.pbs on the PBS cluster's H200 GPUs, in
# bfloat16 (config train.amp_dtype).
#   21  cb_flood_events  7 models x seeds 0-2   (held-out flood events)
#   15  cb_flood_id      5 models x seeds 0-2   (in-distribution split)
# The runs they replace must first have moved into results/label3_as_water/: the new ones write
# the same names. Run from /scratch/PBS_PROJECT/PBS_USER/vinuni/logs so the logs collect there.
#   bash ../code/scripts/submit_ks_matrix.sh                  # prints the qsub commands
#   bash ../code/scripts/submit_ks_matrix.sh --go [after_id]  # submits, optionally after a job (the canary)
JOB=/scratch/PBS_PROJECT/PBS_USER/vinuni/code/scripts/pbs_job.pbs
R=/scratch/PBS_PROJECT/PBS_USER/vinuni/code/results
if ls "$R"/*_cb_flood_events_s[0-2].json "$R"/*_cb_flood_id_s[0-2].json >/dev/null 2>&1; then
  echo "run files of the Kuro Siwo tasks are still in $R: move them into label3_as_water/ first" >&2
  exit 1
fi
DEP=""
[ -n "$2" ] && DEP="-W depend=afterok:$2"
sub() {  # sub <data> <model> <seed> <name>
  local cmd="qsub $DEP -N $4 -v MODEL=$2,DATA=$1,SEED=$3 $JOB"
  if [ "$GO" = 1 ]; then echo "$1 $2 s$3 $($cmd)"; else echo "$cmd"; fi
}
short() {  # job-name code of a model (PBS names stay under 15 characters)
  case "$1" in
    baseline_unet) echo base ;; scalematched_unet) echo scale ;; control_scratch) echo ctrl ;;
    foundation_fullft) echo moco ;; foundation_lora) echo lora ;;
    foundation_softcon) echo softc ;; foundation_decur) echo decur ;;
  esac
}
GO=0; [ "$1" = "--go" ] && GO=1
for m in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora foundation_softcon foundation_decur; do
  for s in 0 1 2; do sub cb_flood_events "$m" "$s" "ev_$(short $m)_$s"; done
done
for m in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora; do
  for s in 0 1 2; do sub cb_flood_id "$m" "$s" "id_$(short $m)_$s"; done
done
