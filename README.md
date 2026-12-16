# Where Sentinel-1 water maps fail on unseen flood events

Code and registered hypotheses of the study

> Nguyen, H.-N., Bui, V.-L., Nguyen-Ngoc, D. (2026). Land cover, slope and input limit Sentinel-1
> flood mapping on unseen events more than pretraining or network size. Manuscript under review.

The results files of every run, the derived data and the trained weights are archived on figshare and
will be public at https://doi.org/10.26188/35146075 when the article is published.

Eight convolutional networks were trained identically on Sentinel-1 chips of 15 Kuro Siwo flood events and
tested on five events kept out of training, beside two rules without learnt features (a backscatter
threshold and a change rule) fitted on the same events: a U-Net of 7.8 million parameters (the
baseline), the same U-Net widened to 194 million (the size control), a ResNet-50 U-Net trained from
random weights (the priors control), the same network started from ImageNet weights, and four versions
of it whose encoder was pretrained on Sentinel-1 by MoCo, SoftCon or DeCUR (MoCo also adapted through
low-rank adaptation). Every held-out pixel was scored by its land cover and slope under registered
hypotheses, with intervals over the five events from an exact bootstrap. Five of the networks were
also trained on UrbanSARFloods, from post-event intensity alone and from all eight images, the
comparison was repeated on DFC2020 and on Copernicus-Bench's in-distribution split of Kuro Siwo, and
every network was scored on a Typhoon Yagi scene against the Copernicus Emergency Management Service
map EMSR754, as fetched and with its speckle matched to that of the training chips.

## Contents

| Path | What it holds |
|---|---|
| `PREREGISTRATION.md` | The studies, hypotheses, models, seeds, test events and outcome measures, committed before any of their runs, with every later change as a dated amendment |
| `PREREGISTRATION_history.txt` | Every change to `PREREGISTRATION.md`, with the commit and date of each, from the project's version control |
| `code/src/` | Networks (`models.py`, `foundation.py`, `build.py`), inputs, data loaders, training (`train.py`), losses, metrics, land cover and slope strata (`strata.py`), the classical rules (`classical.py`) and the local coefficient of variation that measures speckle (`speckle.py`) |
| `code/scripts/` | The job scripts that ran the study, for a PBS cluster (`*.pbs`) and a Slurm cluster (`slurm/*.slurm`), and the Python scripts they call: downloads (each file checked against its checksum), training, scores by setting (`eval_stratified.py`), UrbanSARFloods scoring, the attribution analysis, the classical rules (`fit_classical.py`), the speckle statistics (`speckle_stats.py`), the Typhoon Yagi check against EMSR754 (`yagi_reference.py`, `yagi_emsr754_eval.py`), the bootstrap over events (`event_uncertainty.py`), the summary (`collect_results.py`) and `check_numbers.py`, which checks every table cell and quoted number of the paper against the results files |
| `code/configs/config.yaml` | Paths, models, seeds and UrbanSARFloods bands (the support threshold of the scores by setting, 10,000 water pixels, is set in `code/scripts/collect_results.py`) |
| `code/figures/` | The scripts that draw the paper's figures |
| `code/requirements-pbs.txt` | The pinned Python environment (Python 3.11.7) |

## Data and weights

The figshare record holds what this code reads and writes beyond the public datasets:

- `results.zip`: unzip it at the top of this repository to create `results/`, one JSON file per run and
  the summary the paper reads (`results/summary_clean.json`);
- `derived_data.zip`: unzip it in `code/` to create `code/data/`, with the event split, the land cover
  and slope of every held-out pixel, the Typhoon Yagi scene as used and its EMSR754 reference on the same grid;
- the trained weights, one `<run>_best.pt` per network, task and seed, to place in `code/results/`;
- `SHA256SUMS.txt`, to check every file.

## Reproducing the study

1. **Environment.** Python 3.11.7 with the packages of `code/requirements-pbs.txt` (PyTorch 2.12.1,
   torchvision 0.27.1, torchgeo 0.8.1, segmentation-models-pytorch 0.5.0). `code/scripts/build_wheels.pbs`
   and `build_env.pbs` build it on a PBS cluster; `code/scripts/slurm/build_env.slurm` builds it with
   the CUDA 12.6 builds of PyTorch for older GPU drivers.
2. **Data.** `code/scripts/download_flood_s1.pbs` (Kuro Siwo as packaged by Copernicus-Bench),
   `download_urbansarfloods.pbs` and `download_dfc2020.pbs` fetch the datasets and check each file;
   `stratify_job.pbs` reads ESA WorldCover and the Copernicus DEM for every held-out chip from the
   Microsoft Planetary Computer, and `fetch_yagi_scene.py` the Typhoon Yagi scene. The pretrained
   Sentinel-1 encoders (SSL4EO-S12 MoCo, SoftCon and DeCUR ResNet-50 weights) are downloaded by torchgeo
   from their authors and are not redistributed here; `fetch_imagenet_job.pbs` fetches the ImageNet
   ResNet-50 weights at the revision segmentation-models-pytorch pins, and `yagi_reference_job.pbs`
   the EMSR754 product of the Copernicus Emergency Management Service.
3. **Training and scoring.** `code/scripts/submit_ks_matrix.sh` submits 36 of the Kuro Siwo runs (NVIDIA H200), and
   `qsub -v MODEL=foundation_imagenet,DATA=cb_flood_events,SEED=<0|1|2> code/scripts/pbs_job.pbs` the three
   ImageNet-initialised runs;
   `code/scripts/slurm/submit_runs.sh` the UrbanSARFloods and DFC2020 runs (NVIDIA L40S and A100), all
   in bfloat16. `strata_eval_job.pbs` computes the scores by land cover and slope, and `analyses_job.pbs`
   (`STEPS="fit speckle rules byevent yagi uncertainty"`) the classical rules, the speckle statistics,
   the counts by event, the Typhoon Yagi evaluation and the bootstrap over events.
4. **The paper's numbers.** `collect_results.py` gathers the results files into `summary_clean.json`, and
   `check_numbers.py --results results --draft <manuscript in markdown>` checks every number the paper
   prints against them.

The study ran on two clusters, named here by their schedulers: the PBS cluster (NVIDIA H200 GPUs)
and the Slurm cluster (NVIDIA A100 and L40S GPUs); `PREREGISTRATION.md` records which runs ran where.
The job scripts carry the paths of the clusters they ran on. The project and user names in them are
replaced by `PBS_PROJECT`, `PBS_USER` and `SLURM_PROJECT`: set your own before running them.

## Licence

The code is released under the MIT licence (`LICENSE`). The files on figshare are released under
CC BY 4.0. The datasets the study reads, and the pretrained encoders it starts from, keep their own
licences.

## Citation

See `CITATION.cff`.
