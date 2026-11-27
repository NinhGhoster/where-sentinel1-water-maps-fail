#!/bin/bash
# The Slurm cluster counterpart of scripts/figures_job.pbs: the figures drawn from the summary
# (fig_usf_effects, fig_effects_by_setting) and, from a copy of its inputs, fig_yagi.
# Run after summary.slurm, from its summary_clean.json:
#   sbatch scripts/slurm/figures.slurm
#   sbatch --export=ALL,FIGS="fig_usf_effects fig_effects_by_setting" scripts/slurm/figures.slurm
#   rsync -a slurm:/data/gpfs/projects/SLURM_PROJECT/vinuni/summary/figures/ empirical_paper/figures/
# For a journal: FIG_FONT="Liberation Sans" (Arial's metrics; Arial is not installed) and
# FIG_DPI=500, written to OUT (default $V/summary/figures); fig_yagi needs the Yagi scene and
# the seed-0 water maps copied into $V/summary/yagi/ (from the Mac's code/data and code/results):
#   sbatch --export=ALL,FIGS="fig_effects_by_setting fig_usf_effects fig_yagi",FIG_FONT="Liberation Sans",FIG_DPI=500,OUT=/data/gpfs/projects/SLURM_PROJECT/vinuni/summary/figures_journal scripts/slurm/figures.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p cascade
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J figures
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
cd "$V/code"
OUT="${OUT:-$V/summary/figures}"
for f in ${FIGS:-fig_usf_effects}; do
  if [ "$f" = fig_yagi ]; then
    python figures/fig_yagi.py --scene "$V/summary/yagi/nv_yagi_2026-10-11.npz" --pred "$V/summary/yagi/nv_yagi_pred_cb_flood_events.npz" --out "$OUT"
  else
    python "figures/$f.py" --summary "$V/summary/results/summary_clean.json" --out "$OUT"
  fi
done
