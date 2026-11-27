#!/bin/bash
# Retrain the June study with the epoch chosen on validation and the score
# taken on test (decided 2026-10-11): 38 runs of scripts/pbs_job.pbs.
#   21  cb_flood_events  7 models x seeds 0-2   (held-out flood events: the headline)
#   12  cb_dfc           4 models x seeds 0-2   (DFC2020 water: the replication)
#    5  cb_flood_id      5 models x seed 0      (in-distribution reference)
# Run from /scratch/PBS_PROJECT/PBS_USER/vinuni/logs so the logs collect there.
#   bash ../code/scripts/submit_clean_matrix.sh                  # prints the qsub commands
#   bash ../code/scripts/submit_clean_matrix.sh --go [after_id]  # submits, optionally after a job
JOB=/scratch/PBS_PROJECT/PBS_USER/vinuni/code/scripts/pbs_job.pbs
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
for m in baseline_unet scalematched_unet control_scratch foundation_fullft; do
  for s in 0 1 2; do sub cb_dfc "$m" "$s" "dfc_$(short $m)_$s"; done
done
for m in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora; do
  sub cb_flood_id "$m" 0 "id_$(short $m)_0"
done
