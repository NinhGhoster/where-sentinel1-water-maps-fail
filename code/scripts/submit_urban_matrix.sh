#!/bin/bash
# Submit the UrbanSARFloods comparison: 5 models x 3 seeds (15 jobs).
#   bash scripts/submit_urban_matrix.sh                 # prints the qsub commands
#   bash scripts/submit_urban_matrix.sh --go            # submits them
#   DATA=urbansarfloods_all bash scripts/submit_urban_matrix.sh --go   # the 8-band setting
DATA="${DATA:-urbansarfloods}"
for MODEL in baseline_unet scalematched_unet control_scratch foundation_fullft foundation_lora; do
  for SEED in 0 1 2; do
    CMD="qsub -N usf_${MODEL:0:6}_$SEED -v MODEL=$MODEL,SEED=$SEED,DATA=$DATA scripts/urban_job.pbs"
    if [ "$1" == "--go" ]; then $CMD; else echo "$CMD"; fi
  done
done
