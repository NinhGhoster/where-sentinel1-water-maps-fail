# Pre-registration: regime-stratified tests of pretraining priors versus parameter scale

Written on 2026-10-11, before any UrbanSARFloods model was trained and before
any model was scored by land cover or terrain. The git commit that adds this
file dates it. Results will be reported whatever they show; any departure from
this plan will be stated in the paper.

## Correction carried into the paper

The benchmark of the existing runs, the Copernicus-Bench `flood_s1` task, is
drawn from **Kuro Siwo** (Bountos et al., 2024), not Sen1Floods11: torchgeo's
`CopernicusBenchFloodS1` says so, and its files (SL1/MS1 images, MK0 masks,
`grid_dict` splits) are Kuro Siwo's. `draft.md` and `RESULTS_sen1floods11.md`
call it Sen1Floods11; the rewrite corrects this. The numbers stand; the dataset
name and any comparison with published Sen1Floods11 baselines change.

## Models (unchanged from the earlier runs)

| Name | What it is | Role |
|---|---|---|
| `baseline_unet` | U-Net, 7.8M parameters, from scratch | baseline |
| `scalematched_unet` | the same U-Net at 194M parameters, from scratch | scale control |
| `control_scratch` | ResNet50 U-Net, random initialisation | priors control |
| `foundation_fullft` | the same ResNet50 U-Net, Sentinel-1-pretrained (SSL4EO-S12 MoCo), fully fine-tuned | treatment |
| `foundation_lora` | as above, adapted with LoRA | treatment, efficient |

Priors gain = `foundation_fullft` minus `control_scratch` (same architecture).
Scale effect = `scalematched_unet` minus `baseline_unet` (both from scratch).
Gains are computed per seed (seeds 0, 1, 2, paired), then averaged; "exceeds
its SD" means the mean exceeds the standard deviation across the three seeds.

## Study 1: UrbanSARFloods, flooded open versus flooded urban areas

Data: UrbanSARFloods (Zhao et al., 2024; CC BY 4.0), its own training and
validation lists, and its three test events scored over whole scenes (Weihui,
China, 27 July 2021; Jubba, Somalia, 1 December 2023, two scenes; Nova
Kakhovka, Ukraine, 9 June 2023). Primary input: post-event intensity VV and VH
(2 bands, what the pretrained encoders saw). Secondary input: all 8 bands
(pre- and post-event intensity, pre- and co-event coherence), the pretrained
first layer mapped onto them by `inputs.inflate_conv`. Training: 60 epochs at
most, early stopping after 15 without improvement, batch 8, class-weighted
cross-entropy plus Dice, epoch chosen by the mean IoU of the two flood classes
on the validation chips. Outcome: F1 (primary) and IoU per class, per test
scene and pooled over the scenes, mean and SD over three seeds.

Harness check, before the comparison is read: the 8-band `baseline_unet` is set
beside Zhao et al.'s from-scratch U-Net (their Tables 3 and 4). It need not
match, but a gross shortfall would stop the analysis.

- **H1, priors where maps fail.** In the primary input, the priors gain in
  pooled F1 is larger for urban floods than for open floods (the difference
  of the gains exceeds its SD).
- **H2, scale.** `scalematched_unet` does not exceed `baseline_unet` in pooled
  urban-flood F1 by more than its SD.
- **H3, the regime gap.** Every model scores a lower F1 on urban than on open
  floods in every test scene.
- **H4 (secondary, 8 bands).** With coherence available, every model's
  urban-flood F1 is higher than with 2 bands, and the priors gain keeps the
  direction of H1. Exploratory.

## Study 2: the held-out Kuro Siwo regions by land cover and terrain

The checkpoints of the existing cross-region runs (15 training regions, 5
held-out regions, three seeds; plus SoftCon and DeCUR) are scored again, with
no retraining, within strata: ESA WorldCover 2021 groups (built-up, cropland,
tree cover, grass and shrub, bare, herbaceous wetland, permanent water) and
slope from the Copernicus GLO-30 DEM (steep at 10 degrees or more, the
threshold the regime labels use). Outcome: dataset-level water IoU and F1 per
stratum. A stratum with fewer than 10,000 water pixels across the held-out
chips is reported but not interpreted.

- **H5.** The priors gain is larger in the built-up and steep strata than in
  the cropland and grass-and-shrub strata.
- **H6.** The scale effect is not positive (does not exceed its SD) in any
  stratum that meets the support threshold.

## What is fixed now

No seeds are added after results are seen; the test events, strata, threshold
and outcomes above do not change; both input settings are reported, the
primary one first.

## Amendments

**2026-10-11, before any stratified or UrbanSARFloods result existed.** The
"regions" of the cross-region split are Kuro Siwo flood events, the first part
of each chip's path (events 275, 277, 502, 555 and 1111006 are held out;
ood_split.json). Two additions, neither carrying a hypothesis:

- Study 2 also reports each held-out event's scores (all of its chips), as a
  description of where the pooled score comes from.
- The June checkpoints are re-scored as June scored them (in-distribution and
  cross-region flood_s1, DFC2020, saliency, Typhoon Yagi), so that the paper
  quotes those numbers from files; a re-scored number that differs from the
  June log is reported as it is, with the difference.

**2026-10-11, later the same day, before any retrained or stratified result
existed.** The June runs chose each model's epoch on the very chips they
reported: the five held-out events, DFC2020's validation split, and
flood_s1's validation split (`train.py` of commit e52254b). Those scores are
optimistic, although every model was treated alike. The authors decided to
retrain the June design with the epoch chosen on validation chips and the
score taken once on test chips (`src/splits.py`, `src/train.py`, data names
`cb_*`):

- Held-out events (`cb_flood_events`): training uses the chips of the 15
  training events in Copernicus-Bench's train and test splits; validation uses
  their chips in its val split; the test set is every chip of the five
  held-out events, as before. Seven models (the five above, SoftCon, DeCUR),
  seeds 0 to 2.
- DFC2020 (`cb_dfc`) and in-distribution flood_s1 (`cb_flood_id`): the
  datasets' own train, validation and test splits; four models by three seeds,
  and five models at seed 0.

Training settings are otherwise those of June. Study 2 and the saliency and
Typhoon Yagi analyses use the retrained models; the June checkpoints are kept
only to show whether the June numbers reproduce. Because the June numbers are
known, the retrained comparison of pretraining and scale is a replication of
a seen result, not a blind test; the hypotheses H5 and H6 and Study 1 are
unaffected.

**2026-10-11, before any UrbanSARFloods model was trained.** The band order
of the UrbanSARFloods files follows Zhao et al.'s Fig. 1, not the list in
their Sec. 3: coherence first (pre-event VH, VV; co-event VH, VV), then
intensity in dB (pre-event VH, VV; post-event VH, VV). The inspection of the
real files shows it (data/urbansarfloods/inspect_urbansarfloods.txt): over
open-flood pixels the last two bands fall to -22.4 and -17.7 dB, while the
two before them barely move. The primary input is therefore bands 7 and 8
(VH, VV), and the pretrained first layer is mapped onto that order. Pixels
whose bands are all exactly 0 are treated as missing, like NaN, because one
of 60 sampled chips fills a gap with 0 dB. Nothing else in Study 1 changes.

**2026-10-13, before any two-band UrbanSARFloods run had started.** The PBS cluster's GPU
queue had held the 15 two-band runs for four hours without starting one, so
they were split between two clusters by seed. Seed 0 (five networks) stays on
the PBS cluster: NVIDIA H200, PyTorch 2.12.1 built for CUDA 13.0. Seeds 1 and 2 (ten runs)
moved to the Slurm cluster: NVIDIA A100 (80 GB), the same
code and package versions, except that PyTorch 2.12.1 and torchvision 0.27.1
are built for CUDA 12.6, the newest that the Slurm cluster's GPU driver runs
(`scripts/slurm/`). Each seed's five networks thus train on the same hardware
and software, so the per-seed differences behind H1 and H2 compare like with
like; the run files record each run's GPU. Every run is trained once, on one
cluster; none is repeated on the other. The Slurm cluster's runs start only after its
environment and its copy of the data pass the checks the PBS cluster runs passed (the
smoke test, the three pretrained encoders, the cache check; the data files
match the SHA-256 sums of the PBS cluster download). Nothing else in Study 1 changes.

**2026-10-13, later the same day, still before any two-band run had started.**
Once the Slurm cluster's checks had passed (the data files matched the PBS cluster download's
SHA-256 sums and archive listing; the cached chips matched the files; on a GPU
the environment, the three encoders and the smoke test passed), its scheduler
planned the last A100 start for the next evening, while its L40S GPUs (48 GB;
the largest network had used 28 GB on the PBS cluster) were free within the hour. Seed 2's
five runs therefore moved to L40S. Each seed's five networks still share one
GPU type and one environment: seed 0 H200 (the PBS cluster), seed 1 A100 and seed 2 L40S
(the Slurm cluster).

**2026-10-13, evening, before any comparison behind H1 to H3 had been computed.**
Under float16 mixed precision (training, and the scoring of the UrbanSARFloods
test scenes), the wide U-Net (`scalematched_unet`) collapsed: its validation
score fell at one epoch to exactly 0.000 and stayed there. On DFC2020 (the PBS cluster,
H200, the runs of 2026-10-11) this happened with all three seeds, at epochs 40,
65 and 55 (counted from 0, as the logs count them), from validation IoUs of
0.965, 0.972 and 0.972; early stopping then ended each run 30 epochs after its
best epoch (34, 56 and 54), while the other three networks chose epochs 65 to
123. On UrbanSARFloods (two bands) it happened with seed 2 at epoch 7 (L40S) and
seed 1 at epoch 9 (A100). It happened in no run of the other networks, nor in
the wide U-Net's four Kuro Siwo runs, whose dips recovered. Validation runs in
float32, so a score of exactly 0 means that no pixel was assigned to a flood
class, which is what a network whose outputs are NaN gives; this fits a value
beyond float16's largest, 65,504, leaving a BatchNorm layer with non-finite
running statistics, which the gradient scaler (it skips steps with non-finite
gradients) does not prevent. The collapse cut the wide U-Net's training short,
so its scores understate it, and in the direction H2 predicts. At this point the
float16 DFC2020 results had been read and drafted, and three UrbanSARFloods
seed 2 runs (baseline U-Net, priors control, MoCo) had been scored on the test
scenes, but no comparison behind H1 to H3 had been computed.

The authors decided:

- Training runs in bfloat16 mixed precision, which has the range of float32,
  without the gradient scaler; the test scenes are scored in float32, as the
  validation chips are; a run stops with an error if any weight or BatchNorm
  statistic becomes non-finite (`train.amp_dtype` in `configs/config.yaml`,
  `src/train.py`, `src/usf.py`).
- All 15 two-band UrbanSARFloods runs are trained anew this way, on the GPUs
  set above (seed 0 H200 on the PBS cluster, seed 1 A100 and seed 2 L40S on the Slurm cluster).
- All 12 DFC2020 runs are trained anew this way on the Slurm cluster's L40S GPUs, four
  networks and three seeds on one GPU type, from a copy of the data checked
  against the same MD5 sum as the PBS cluster's (`scripts/slurm/dfc_job.slurm`); the
  paper's DFC2020 numbers come from these runs.
- The float16 runs are kept as a record, not reported as results
  (`results/float16/`; their checkpoints in `code/results/float16/`).
- The 26 Kuro Siwo runs (held-out events and in-distribution) and the
  eight-band harness check are kept as they are: none of them collapsed, and
  the harness check serves only to check the code. The paper states which
  precision each set of runs used.

Nothing else changes: the hypotheses, networks, seeds, data, the other training
settings, epoch selection and outcomes are those registered above.

**2026-10-13, later that evening: the check of the cause.** The last
checkpoints saved before the two UrbanSARFloods collapses (seed 2, epoch 6;
seed 1, before epoch 9) were run over 400 training chips under float16, as
training and the test scenes had run them (`scripts/diag_activation_range.py`,
`hpc/slurm/logs/diagrange_32872767.out`). In evaluation, the input of the
first BatchNorm layer of the wide U-Net's decoder reached 58,300 and 64,060,
89% and 98% of float16's largest number; no value was yet non-finite. In
the other four networks of seed 2 the largest input of any BatchNorm layer
stayed 13 to 192 times below that number. The collapse of the next epochs is
therefore what float16 overflow would produce, and bfloat16 removes it.

**2026-10-13, night, before any comparison behind H1 to H3 had been read.**
The PBS cluster's GPU queue had not started the five seed-0 two-band runs in almost ten
hours (no H200 was free, and 425 jobs were waiting), while the Slurm cluster's scheduler
expected to start one on an L40S within three hours. The five runs, none of which
had started, were cancelled on the PBS cluster and submitted on the Slurm cluster's L40S GPUs
(`scripts/slurm/submit_runs.sh --go-seed0`; both clusters' `logs/submitted.txt`).
All 15 two-band runs now train on the Slurm cluster, in one environment: seeds 0 and 2 on
L40S, seed 1 on A100, so each seed's five networks still share one GPU type. By
then the DFC2020 summary had been made (`scripts/slurm/summary.slurm`); as it
does whenever it runs, the collector also computed the UrbanSARFloods comparisons
over the seven two-band runs then finished, but that part was not read. Nothing
else changes.

**2026-10-14, written after the comparison behind H1 to H3 had been read, to
record a decision of 2026-10-12, taken after the harness check and before any
two-band run had started.** When the harness check had passed, the authors chose
to train the 15 two-band runs and not the 14 eight-band runs of the secondary
input, to save computing time: the estimate then was 4.9 to 6.4 thousand service
units for the two-band runs, and 9.4 to 12.4 thousand with the eight-band runs,
of the 15.1 thousand left on the PBS cluster. H4 is therefore not tested, and the eight-band
input appears only in the harness check; this departs from "both input settings
are reported" above. After H1 to H3 had been read, the collector gained, as
description that tests nothing, precision and recall, the share of each flood
class's errors that lie between it and no flood, each scene's pixel support, and
the effects within each scene (`scripts/collect_results.py`). Nothing else changes.

**2026-10-14, afternoon, after the two-band comparison (H1 to H3) and the
draft's results had been read, and before any run below had started.** The
authors decided to make the analyses that the amendments above had left out or
limited to one seed. Every run below is reported, whatever it shows.

- **H4 after all.** The eight-band runs of the secondary input are trained, so
  that H4 is tested: all five networks with seeds 0 to 2 (15 runs), in bfloat16
  on the Slurm cluster, seeds 0 and 2 on L40S and seed 1 on A100 GPUs, so that each
  eight-band run is compared with the two-band run of the same network and seed
  on the same GPU type (`scripts/slurm/submit_runs.sh --go-eight`).
- **The harness check.** The float16 harness check (baseline, seed 0, the PBS cluster
  H200) stays a code check. Its files move into `results/float16/` (and
  `code/results/float16/` on the PBS cluster and the Mac), because its bfloat16 repeat
  writes the same names.
- **How H4 is read.** H4 is evaluated as `scripts/collect_results.py` (`h4`)
  now fixes it, before any eight-band run had started:
  - (a) for every network, the pooled urban-flood F1, mean over seeds, is higher
    with eight bands than with two (whether every seed agrees is reported beside);
  - (b) with eight bands, the priors gain keeps the direction H1 states: the
    urban gain minus the open gain (MoCo minus the priors control, pooled F1, per
    seed) has a positive mean (whether it also exceeds its SD, as H1 asks, is
    reported beside).
- **H4 is no longer blind.** It stays exploratory. The two-band side of the
  comparison and the single eight-band harness run were known when this was
  decided.
- **Seeds 1 and 2 where the draft rests on seed 0 alone.** This departs from "no
  seeds are added after results are seen" above. They are added for:
  - the in-distribution reference: five networks, 10 runs, on the PBS cluster's H200 GPUs as
    seed 0, but in bfloat16, the format of every run trained since 2026-10-13,
    where seed 0 used float16;
  - the saliency analysis and the Typhoon Yagi check: the MoCo network and its
    priors control of the existing held-out-event runs with seeds 1 and 2, scored
    as seed 0 was (`scripts/xai_yagi_job.pbs`, `scripts/yagi_landcover_job.pbs`,
    now with `SEED`).

Each seed is reported beside seed 0. Nothing else changes.

**2026-10-14, evening, a note on the amendment above, before any of its PBS cluster
jobs had started.** Two hours after submission, the PBS cluster's GPU queue had started none
of them (no GPU free, 353 jobs waiting). Two changes follow.

- **The 10 in-distribution runs move to the Slurm cluster.** They train on the Slurm cluster's L40S
  GPUs, so seeds 1 and 2 share one GPU type, from a copy of the Kuro Siwo archive
  checked against the same MD5 as the PBS cluster's (`scripts/slurm/download_flood.slurm`,
  `scripts/slurm/flood_job.slurm`). They were cancelled on the PBS cluster before starting.
- **The saliency and Yagi jobs of seeds 1 and 2 run on the PBS cluster's CPUs** (normal
  queue), in float32 as on the GPU.

Each comparison is still made within one seed, on one type of hardware. Nothing
else changes.

**2026-11-11, before any example chip or tile had been chosen, drawn or viewed.**
The first author asked for more figures: until now the paper showed images only
of the Typhoon Yagi scene. Six are added. None tests a hypothesis and none adds a
result; they draw what the runs above produced. Three show examples, so the
rules that choose the examples are fixed here, before the jobs that apply them
have run.

- **A map of the flood events** (every event, no choice): the 20 Kuro Siwo
  events of the split, the UrbanSARFloods events and the Typhoon Yagi scene,
  each at the mean centre of its chips or scenes (`scripts/describe_events.py`).
- **A diagram of the seven networks and the two comparisons**, and **the IoU of
  each network against its number of parameters** on the three test sets: drawn
  from `summary_clean.json`, every network and every seed.
- **Example chips by setting.** One held-out chip for each of the four strata
  that H5 names, in the order built-up, steep, cropland, grass and shrub: among
  the held-out chips in which reference water covers at most half of the pixels,
  the chip with the most reference water pixels inside that stratum (the earlier
  chip in a tie); a chip already chosen for an earlier stratum is passed over.
  Each is shown with the maps of the baseline, the priors control and the MoCo
  network of seed 0 (`scripts/example_chips.py`). The choice reads the reference
  and the strata only, never a network's output.
- **An example of urban flooding.** In the Weihui scene, the test scene with the
  most flooded urban pixels, the 512-pixel scoring tile with the most flooded
  urban pixels (the earlier tile in a tie), shown with its pre-event and
  post-event VV intensity, its pre-event and co-event VV coherence, the reference,
  and the maps of the priors control and the MoCo network of seed 0, each from
  post-event intensity and from all eight images (`scripts/example_urban.py`).
  Again the choice reads the reference only.
- **Saliency examples.** All six examples that the saliency analysis of seed 0
  saved on 2026-10-12: the first six held-out chips with at least 50 water
  pixels, in the order the chips are read, with the saliency of the MoCo network
  and of its priors control. (The first four of these chips had been seen in
  June's working figure, with the June networks' saliency; nothing is chosen
  here.)

Whatever the chosen chips and tile show is what the paper shows: none is
replaced after it has been seen. The example jobs run on the PBS cluster's CPUs (normal
queue), in float32. Nothing else changes.

**2026-11-12, a defect found in the reference of Kuro Siwo, written before its
effect had been measured.** While the example chips of the amendment above were
being chosen, `scripts/example_chips.py` stopped on a check of its own: the
reference of the 1,088 held-out chips holds a fourth value, 3, in 816,371
pixels, 9.5% of the 8,571,742 pixels this study has counted as water. Kuro
Siwo's own code names value 3 "Invalid pixels" and leaves it out of every loss
and score (`ignore_index=3` in its trainers and utilities), and
Copernicus-Bench's configuration of `flood_s1` does the same
(`ignore_index: 3`). This study's loader (`datasets.to_xy_flood`) took every
value of 1 or more as water. In all 36 Kuro Siwo runs (held-out events and
in-distribution split) the invalid pixels were therefore water when the networks
were trained, when the epoch was chosen and when the test chips were scored, and
they are in the scores by setting, in the saliency analysis and in every number
the draft derives from them. The draft's statement that every pixel is labelled
as permanent water, flood or no water is wrong.

Nothing is changed yet. A diagnostic (`scripts/diag_label3.py`) first measures
the defect with the saved networks:

- where value 3 lies, by event and by split, against Kuro Siwo's mask of valid
  pixels (`MK0_MNA`) and against the post-event image;
- for each saved network of the two Kuro Siwo tasks that the PBS cluster holds (the 21
  held-out-event runs and the five in-distribution runs of seed 0), the test
  scores as reported, with the invalid pixels left out, and with them counted as
  no water, pooled and, for the held-out events, by setting, with the two effects
  under each reading, and the share of the invalid pixels each network maps as
  water;
- the label values of DFC2020, whose loader takes class 10 as water and every
  other value as not water.

Whether the saved networks are scored again without the invalid pixels, or the
Kuro Siwo runs are retrained with them ignored, is the first author's decision,
to be recorded here before it is carried out. The example chips by setting and
the saliency examples of the amendment above wait for it. UrbanSARFloods is not
affected: its loader leaves out unlabelled and no-data pixels.

**2026-11-16, the first author's decision on the defect above, recorded before
any of it is carried out.** All 36 Kuro Siwo runs are retrained with the invalid
pixels ignored. The first author chose this over scoring the saved networks
again, after reading the diagnostic (`results/label3_diagnostic.json`).

- **What ignored means.** Water is reference value 1 or 2. A pixel with value 3
  enters neither term of the loss, nor the validation score that chooses the
  epoch, nor any test score: pooled, by setting or by event. The input is
  unchanged: each chip is standardised over all of its pixels, as before.
- **The runs.** The same 36: seven networks on the held-out-event split and five
  on the in-distribution split, seeds 0 to 2, with the same splits, loss weights,
  optimiser, schedule and stopping rule. All train in bfloat16 on the PBS cluster's H200
  GPUs, so that every Kuro Siwo run shares one number format, one type of GPU
  and one build of the software; float16 stands behind no reported Kuro Siwo
  number any more.
- **What follows from them**, each for seeds 0 to 2: the scores by setting and
  by event (H5 and H6 as registered; the support threshold of 10,000 water
  pixels applies to the water pixels that remain), the saliency analysis, and
  the Typhoon Yagi check with its land cover table; then every table, figure and
  number of the paper that rests on these.
- **The saliency analysis**, restated for the corrected reference before it is
  run again: the score whose gradient is taken is the predicted water
  probability summed over the chip's valid pixels; the chips are those with at
  least 50 water pixels (values 1 and 2); the share of saliency inside the water
  is taken over the chip's valid pixels, and so is the water share it is
  compared with.
- **Not blind.** The outcome of H5 and H6 on the defective runs, and the
  diagnostic's scores without the invalid pixels, have been read.
- **The earlier files.** The files of the 36 defective runs and of the analyses
  built on them move, on every machine, into `label3_as_water/` beside the files
  they leave, as the float16 files moved into `float16/`. The diagnostic stays in
  `results/` as the record of the defect.
- **The examples.** The example chips by setting, chosen on 2026-11-12 with water
  as value 1 or 2 (chips 743, 87, 627 and 201 of the held-out set, none with an
  invalid pixel), stand; their maps are drawn again from the retrained networks.
  The saliency examples are again the first six chips the analysis reads.
- **Unchanged.** DFC2020, which holds no unlabelled value, and UrbanSARFloods.

**2026-12-15, four additions, written before any of them had been run.** After the
desk rejection by Remote Sensing of Environment (2026-12-09), a search of the
literature found studies close to this one: Biswas et al. (2026, preprint) measured
Kuro Siwo's speckle filtering as a local coefficient of variation of 0.154 against
0.437 for unfiltered Sentinel-1 images and recovered much of a failed transfer by
multilooking; GEOID-Flood (Chiriaco et al., 2026, preprint) found an SSL4EO-S12
ResNet-50 no better than an ImageNet one. The first author asked for the four
analyses below (2026-12-15). Each is fixed here, with its scripts committed beside
this amendment, before it is run; nothing already reported changes. The Slurm cluster cannot
be reached, so all of them run on the PBS cluster.

- **Classical rules by setting (H7).** Two rules without learnt features
  (`src/classical.py`), each reading one polarisation of the backscatter in dB: a
  *threshold* on the post-event image, and a *change rule*, water where the
  post-event image is below a threshold or fell by more than a second threshold
  from the pre-event image SL1 (the image torchgeo loads by default). Each rule's
  parameters are those that maximise the pooled IoU of water over the valid pixels
  of the 3,118 training chips of the 15 training events, searched exhaustively
  over thresholds 0.1 dB apart (the change rule 0.25 dB apart, both thresholds
  jointly); the polarisation, VV or VH, is the one with the higher IoU on the 794
  validation chips; the held-out events are then scored once, by setting and event,
  as the networks were (`scripts/fit_classical.py`, `scripts/eval_stratified.py
  --rules`). **H7 (exploratory):** each rule's two lowest IoUs, among the settings
  that meet the support threshold, are in built-up land and on steep terrain, as
  every network's were. How much each network adds to the rules in each setting is
  reported without a hypothesis.
- **An ImageNet control (H8).** `foundation_imagenet`: the ResNet-50 U-Net whose
  encoder starts from the ImageNet weights that segmentation-models-pytorch 0.5.0
  distributes (its pinned revision of `smp-hub/resnet50.imagenet`; first layer
  mapped onto VV and VH by smp), trained on the event-held-out split with seeds 0
  to 2 exactly as the other six ResNet-50 runs were (the PBS cluster H200, bfloat16, same
  settings and stopping rule; weights recorded with their SHA-256 by
  `scripts/fetch_imagenet_weights.py`). **H8:** Sentinel-1 pretraining adds to an
  ImageNet start if the MoCo network scores a higher pooled held-out IoU than
  `foundation_imagenet` with every seed (paired by seed); the ImageNet start is
  as good if it scores at least as high with every seed; otherwise H8 is
  undecided. Reported without a hypothesis: the ImageNet network against the
  priors control and the baseline, by setting and event, and on the Typhoon Yagi
  scene. Any run whose validation score sits at 0.000 is a failure to report.
- **Typhoon Yagi against a reference, unfiltered and with matched speckle (H9).**
  The reference is Copernicus EMS rapid mapping activation EMSR754, area 3
  (Hanoi), delineation product version 1, whose flooded area and flood traces were
  traced on a WorldView-2 image of 14 September 2024, 03:44 UTC, 29 hours after the
  Sentinel-1 scene; the package is checked against its SHA-256
  (`scripts/yagi_reference.py`). Water is the flooded area or ESA WorldCover 2021
  permanent water (EMS maps the flood, not rivers and lakes); flood traces, ground
  that may have been under water at the radar's pass, are left out of the scores;
  pixels outside area 3, outside the WorldView-2 image or in its parts marked "Not
  Analysed" are not scored. The speckle of the scene is matched to that of the
  training chips by a rule fixed now and applied before any network sees the
  filtered scene (`scripts/speckle_stats.py`): the boxcar filter of k x k pixels in
  linear power, k in 3, 5, 7, 9, 11 (or none), whose median local coefficient of
  variation (7 x 7 windows of valid pixels, linear power, post-event image) lies
  closest to that of the 3,118 training chips, averaging VV and VH. Every
  held-out-event network (eight configurations, three seeds) and the threshold rule
  are applied to the unfiltered and the filtered scene as the deployment check
  applied them (tiles of 224 pixels, each standardised; whole tiles only), and
  scored against the reference: IoU, F1, precision, recall and false alarm rate,
  pooled and per WorldCover group (a group with fewer than 10,000 reference water
  pixels is reported, not interpreted), with the share of flood traces and of the
  scene mapped as water (`scripts/yagi_emsr754_eval.py`). **H9:** for each of the
  eight networks, with every seed, the IoU against the reference is higher on the
  filtered scene than on the unfiltered one. If the rule chooses no filter, H9 is
  not tested.
- **Event-level uncertainty.** A second scoring pass of every held-out-event network
  and of both rules counts each setting within each event (`scripts/eval_stratified.py
  --by-event`, CPU, float32), written to separate files; the existing `_strata.json`
  files are not replaced, and the pass's totals are compared with them. An exact
  bootstrap over the five held-out events (all 3,125 equally likely resamples with
  replacement; per resample, each run's IoU from the counts summed over the drawn
  events, networks averaged over seeds, effects paired by seed as registered) gives
  the 2.5th to 97.5th percentiles and the probability above zero of every network's
  IoU by setting, of the setting contrasts (cropland minus built-up, cropland minus
  steep) and of the effects; the pooled effects are also given with each event left
  out in turn, and per event (`scripts/event_uncertainty.py`). No hypothesis: it
  qualifies the statements already made.

The manuscript is to be shortened for IEEE JSTARS; that changes no analysis.
