# NOTES

Plain-language notes per file: what it does, why, and how it was tested.

## src/model/neck.py
**What:** Feature pyramid (FPN) that turns ResNet-34's C3-C5 into P3-P7, plus the optional
StripBlock (Run 2): long thin 1xk and kx1 convolutions added on top of each pyramid level.
**Why:** thin cracks are long in one direction and 1-2 px wide in the other; a long thin kernel
sees them better than a 3x3.
**Fix (2026-11-28):** StripBlock used to compute `x + ReLU(GN(h) + GN(v))`. The GroupNorm scales
start at zero so the block begins as identity, which means the branch outputs exactly 0, and
ReLU's gradient at 0 is 0. So no gradient ever reached the strip convs or norms, and Run 2 would
have been identical to the baseline. The ReLU was removed: now `x + GN(h) + GN(v)`.
**Tested:** `tests/test_strip_block.py`: the block is identity at init, its norm weights/biases
get non-zero gradients, one SGD step changes its output, and it contains no ReLU. Three of these
tests fail on the old code. `tests/test_model.py` still passes.

## src/data/dataset.py
**What:** Reads `data/manifest.csv`, loads each image, resizes the long side to `img_size`, pads
it to a square, and returns `(image, target)` per the data contract (unchanged).
**Fix (2026-11-28):** the manifest's `image` paths were written on Windows with backslashes, so
`os.path.join` produced paths that do not exist on Linux / Colab. A new `image_path()` helper
swaps `\` for `/` before joining (`/` also works on Windows). Manifest unchanged.
**Tested:** `tests/test_dataset_paths.py` builds a one-row manifest with a backslash path to a
temporary image. It checks that the resolved path ends in the forward-slash form and that
`ds[0]` loads with the right size, label and box.

## configs/*.yaml
**What:** one YAML per run; the only thing that differs between the five runs.
**Fix (2026-11-28):** `train.epochs: 30` replaced with `train.total_steps: 9000` in all five.
With epochs, the runs would see different numbers of steps: Run 3/5 add empty images and Run 4/5
repeat rare images, so an "epoch" has a different length in each. 9000 is about 30 baseline epochs
(4,832 damage train images / batch 16 = ~302 steps per epoch). If you change it, change it in
all five.
**Tested:** `tests/test_configs.py` checks that all five configs exist, have the same positive
integer `total_steps`, no `epochs` key, `warmup_iters < total_steps`, seed 42, the same manifest,
and the same batch size.

## src/loss/targets.py
**What:** FCOS target assignment. It decides which grid cell is responsible for which damage box,
and what that cell should learn: the class and the distances (left, top, right, bottom) to the box
sides. The main function is `assign_targets(points, strides, targets)`. It takes `points` and
`strides` straight from the detector's forward output, so targets and predictions use the same
cells. Rule: a cell is positive for a box if its centre is strictly inside the box and the
largest of its four distances falls in that level's size range: P3 [0,64), P4 [64,128),
P5 [128,256), P6 [256,512), P7 [512,inf). The ranges are half-open, so exactly 64 belongs to P4.
If a cell fits several boxes it takes the smallest box; an exact area tie goes to the box listed
first. It returns, per image and per cell:
- `labels`: background = 4
- `reg`: in resized-image pixels, the same units as the head
- `pos`: the positive mask
- `gt_index`: which box the cell was assigned to

`concat_levels()` flattens the per-level predictions into the same cell order. `draw_assignment()`
saves a debug picture with one panel per level.
**Why:** this is the riskiest piece of the loss. If targets and predictions disagree on which cell
is which, the model trains without errors but learns nothing useful.
**Tested:** `tests/test_targets.py` uses the real detector's points/strides at 640 px and 3
hand-made boxes:
- a small 56x40 box, which gets exactly 35 cells, all on P3
- a wide box and a tall box that cross; the shared P4 cell (184, 424) must go to the smaller one

Other checks: every cell matches a slow brute-force loop over the rule; every positive cell is
inside its box and on the right level; every box gets at least one positive; an empty image gives
no positives; `concat_levels` keeps the same cell order as the points. It saves
`runs/debug_targets/three_boxes.png`, which I looked at: positives sit inside their boxes.
**Nearest-cell fallback (2026-11-28):** with the plain rule, 266 of the 11,661 train boxes
(2.3%, boxes scaled to 640) got no positive cell, so the model never trained on them. Most were
thin cracks that fall between the cell centres of the level their size picks. Now, after the normal
rule, every box with no positive (smallest first) gets the P3 cell nearest its centre. P3 has the
densest cells. This happens even if the cell is outside P3's size range, unless that cell is
already positive for another box. The cell centre can sit just outside a very thin box, so any
distance that comes out 0 or negative is set to 1 px, keeping the box loss valid. Normal positives
always have distances > 0 and are not changed. The output has a `fallback` mask marking these
cells; `fallback=False` turns the fallback off.
**Fallback tested:** more tests in `tests/test_targets.py`:
- a 300x6 horizontal box at y 310-316 gets 0 positives without the fallback
- with it, the box gets exactly one cell: the P3 cell (252, 316) nearest its centre (250, 313),
  with target (152, 6, 148, 1). The raw bottom distance was 0.
- a 2 px strip whose raw bottom distance is -2 gets 1 px
- the fallback does not take a cell that another box already owns
- every positive distance is > 0
**Train-split check after the fallback:** 15 of 11,661 boxes (0.1%) still get no positive cell:
D00 9, D10 2, D20 0, D40 4. The fallback gave a cell to 251 boxes. These 15 are left without one
on purpose: their nearest P3 cell already belongs to another box. No positive cell has a distance
<= 0. The median box still gets 24 positive cells.

## src/loss/losses.py
**What:** the training loss, `FCOSLoss(cfg)(out, targets)`. It takes the detector's forward
output and the batch's target dicts. It calls `assign_targets` (with the nearest-cell fallback)
and flattens the predictions with `concat_levels`, so both use the same cell order. Three terms:
- **cls:** sigmoid focal loss over every cell, background included. Alpha and gamma come from
  `cfg["loss"]`. This lets the model learn "no damage here" from the many background cells
  without them swamping the few positive ones.
- **box:** GIoU loss on positive cells only. Predicted and target distances are turned into boxes
  around the same cell centre and compared.
- **ctr:** BCE on positive cells only. The target is FCOS centerness: 1 at the box centre, falling
  toward 0 near an edge. At test time it lowers scores for boxes predicted from cells near an edge.

Each term is summed and divided by the number of positive cells in the batch. That number is
clamped to at least 1, so a batch of only empty images doesn't divide by zero. Total = cls + box +
ctr, equal weights as in FCOS. The maths is done in float32, so it is safe under AMP. It returns
the total loss (for backward) plus each term and the positive count (for logging). Only
`box_loss: giou` is supported; anything else raises an error. Focal and GIoU come from
`torchvision.ops`, which CLAUDE.md allows.
**Why:** this connects the model to the training loop. If any term turns NaN or inf (for example
on an all-empty batch in Runs 3 and 5), training breaks.
**Tested:** `tests/test_losses.py`, with a real (untrained) detector at 320 px:
- **Finite values:** the loss is a finite number and all gradients are finite for an image with
  boxes, for an image with no boxes (box and ctr terms exactly 0, cls > 0), and for a batch mixing
  empty and non-empty images (positive count = sum over the images).

With hand-built predictions instead of a model:
- **Perfect predictions:** box loss < 1e-5 and cls loss < 1e-3; wrong predictions give clearly
  larger values.
- **Normalisation:** two copies of an image give the same loss as one, which shows the division
  by the positive count works.
- **All-empty batch:** the cls term equals the plain focal sum, i.e. divided by 1.
- **Centerness target:** matches hand-computed values.
- **Config check:** an unsupported `box_loss` is rejected.

A one-off check on a real train batch (2 damage + 2 empty images, `configs/empty.yaml`, untrained
model, not part of the test suite) gave cls 1.12, box 0.98, ctr 0.70, 75 positive cells. These
are normal starting values for FCOS.

## train.py
**What:** trains one run from a config: `python train.py --config configs/<run>.yaml`.
- **Setup:** sets the Python, NumPy and torch seeds (the config's `seed`), then builds the train
  loader with `build_train_loader`, the model, and `FCOSLoss`.
- **Exact step count:** trains for exactly `train.total_steps` optimizer steps. When the loader runs
  out, it calls `set_epoch(next number)` on whichever sampler the loader uses and starts it again.
- **Optimiser:** SGD with momentum and weight decay from the config. The learning rate rises
  linearly for `warmup_iters` steps, then follows a cosine curve down to zero at the last step.
  AMP is used on CUDA. Gradients are clipped at `grad_clip`. A NaN or inf loss stops the run with
  the step number.
- **Validation:** every 1000 steps and at the last step, it logs the validation loss on the whole
  val split (damage and empty images, the same for every run).
- **Outputs, in `runs/<name>/`:**
  - `log.csv`: one row per step (lr, total/cls/box/ctr loss, positive cells, gradient norm, val
    losses on val steps, seconds)
  - `step_<k>.pt`: a checkpoint every 3000 steps (model, optimizer, scaler, scheduler, step, config)
  - `last.pt`: the checkpoint at the end
  - `results.json`: config, seed, git commit plus a "dirty" flag for uncommitted changes, GPU,
    torch version, final losses. It is written at the start too, so a crashed run still says what
    it was.
  - `loss_curve.png`

`val_every` and `ckpt_every` can be set under `train:` but default to 1000 / 3000. A config that
still has `epochs` is rejected. It works on Windows with `num_workers > 0`: the work runs under an
`if __name__ == "__main__"` guard, and loader workers are persistent so restarting each epoch is
cheap.
**Debug options:**
- `--overfit N` trains on the first N images of the run's training pool with augmentation off. It
  uses those same N images as the "val" set and writes to `runs/<name>_overfit<N>/`. It also saves
  `overfit_pred.png`: the real boxes next to the predicted boxes (score >= 0.3) for whichever of
  the N images has the most boxes. Both are drawn in original image coordinates, so this also
  checks that `predict()` undoes the resize correctly.
- `--steps` and `--warmup` override the config. They are for debugging only, print a warning
  outside overfit mode, and are recorded in results.json.
- `--device` and `--out-dir` choose the device and output folder.

**Tested:** `tests/test_train.py`:
- **Schedule:** warmup rises linearly to 1; cosine is 0.5 at the midpoint, never rises, and is 0
  at the end.
- **Step loop:** gives exactly the requested number of batches over several epochs, and calls
  `set_epoch` with 0, 1, 2. It also works for a plain shuffled loader.
- **Config check:** `epochs` is rejected.
- **Overfit smoke run:** CPU, 128 px, 2 images, 4 steps, `num_workers=2`, which checks Windows
  worker spawning.
- **Run 5 smoke run:** empty-image mixing plus repeat-factor sampling, 4 steps.

Both smoke runs check every output file, one log row per step, val rows at steps 2 and 4,
results.json fields, and the checkpoint step.

**Overfit check (2026-11-28):**
`python train.py --config configs/baseline.yaml --overfit 16 --steps 500 --warmup 50` on the
RTX 4060 Laptop GPU, AMP on, 375 s. `--warmup 50` was needed because the config's 500-step warmup
would have used up the whole run.
- **Total loss:** 2.8 -> 0.58.
- **Classification:** 1.1 -> 0.0016.
- **Box (GIoU):** 1.0 -> 0.014.
- **Centerness:** 0.70 -> 0.564. Its targets are soft numbers between 0 and 1, so BCE cannot reach
  0; its lowest possible value is the targets' own entropy. For these 16 images that is 0.562, so
  the model is within 0.002 of it. The total therefore cannot go below about 0.56, and 0.58 means
  the model has fit the 16 images.
- **Prediction picture:** `overfit_pred.png` (China_MotorBike_000042, 6 real boxes) shows all 6
  found with the right class and close outlines, plus 2 extra low-score D00 boxes (0.31, 0.36)
  overlapping the cluster at bottom left that NMS (IoU 0.6) did not remove.

**Environment change:** the venv had a CPU-only torch 2.15.0. No CUDA build of 2.15.0 exists yet,
so it now has torch 2.14.1+cu126 and torchvision 0.29.1+cu126 (`requirements.txt` asks for
torch>=2.1). The full test suite passes on it.

## src/data/samplers.py (small change)
`build_train_loader` now uses persistent workers when `num_workers > 0`, because train.py restarts
the loader every epoch and starting fresh worker processes on Windows is slow. Sampling is unchanged.

**Pinned memory turned off (2026-11-28).** Run 5 (configs/all.yaml) crashed at 21:30 with
"Exception in pinned allocator free()" from PyTorch's CachingHostAllocator, a Windows
pinned-memory problem. Its last logged step was 3950 and its last checkpoint step 3000. Every
DataLoader now uses `pin_memory=False`: the training loader (samplers.py), the validation and
`--overfit` loaders (`_loader_kwargs` in train.py) and the loader in evaluate.py. Nothing else
changed (config, seed, steps and sampling are the same).
- **Runs 1 to 4 used pinned memory. All loaders are now unpinned for the Run 5 rerun and for
  evaluation of every run.** Pinned memory only changes how
  fast a batch is copied from CPU to GPU, not which images, augmentations or numbers reach the
  model, so results stay comparable. The GPU was the bottleneck anyway (200-step timing of
  all.yaml: 0.42 s/step in total, 0.39 s of it GPU), so the speed difference is small.
- The crashed run is kept in `runs/run5_all_crashed/`, with its console log `all_crashed.log`.
- Test: `tests/test_samplers.py` builds the training loader for baseline, empty, rare and all
  (plain shuffle, empty-mix, RFS, and both) and checks that `pin_memory` is False. It also checks
  train.py's `_loader_kwargs` and the arguments evaluate.py's `predict_split` passes to DataLoader.

## src/eval/metrics.py
**What:** the evaluation numbers. All of them use original-image pixel coordinates.
- **`coco_map`:** COCO mAP@[.5:.95], AP50, AP75, APs/APm/APl, and per-class AP50 and AP, computed
  with pycocotools. It uses every prediction (no score threshold, at most 100 per image). A class
  with no real boxes in the split reports `None`, not 0.
- **`f1_at_iou`:** the challenge F1. The CRDDC'2022 paper (Arya et al., Sec. III-B, checked
  2026-11-28) says a prediction counts only if its label matches and "IoU>0.5", strictly. TP, FP
  and FN are pooled over all images and classes. The paper doesn't say how two predictions on one
  real box are handled, so I use the standard rule: predictions are matched from the highest
  score down, each to the unmatched same-class real box it overlaps most, and extras count as
  false positives. (The challenge also averages F1 over five country leaderboards; we report one
  pooled F1 on our own test split.)
- **`false_alarms_per_image`:** predicted boxes with score >= the threshold on images with no
  labelled box, divided by the number of those images.
- **`choose_threshold`:** tries thresholds 0.05 to 0.95 in steps of 0.01 and keeps the one with
  the highest F1; ties go to the lowest. Matching starts from the highest score, so the matches
  for "score >= t" are just the top part of one full matching. Matching therefore runs once and
  each threshold is just a count.

**Why:** these are the numbers in the README results table. Computing all of them the same way
for all five runs is what makes the comparison fair.
**Tested:** `tests/test_metrics.py`:
- **Ground truth fed back as predictions:** F1 = 1.0, mAP = AP50 = 1.0, every class AP50 = 1.0,
  0 false alarms.
- **No predictions** (missing entirely or empty lists): F1 = 0 and mAP = 0.
- **IoU threshold:** IoU exactly 0.5 does not count; 0.51 does.
- **Wrong class:** gives 1 FP and 1 FN.
- **Duplicate prediction:** gives 1 TP and 1 FP (F1 = 2/3).
- **Who gets the match:** the higher-scored prediction.
- **False alarms:** a hand-counted case gives 3 boxes / 2 empty images = 1.5.
- **Threshold choice:** the chosen threshold and the whole F1 curve match `f1_at_iou` at every
  threshold.
- **Missing class:** reports `None`.

## evaluate.py
**What:** `python evaluate.py --config configs/<run>.yaml --ckpt runs/<name>/last.pt`. `--ckpt`
defaults to `runs/<name>/last.pt`; we use last.pt, not best.pt.
1. Builds the model from the checkpoint's own config, so the strip block is on or off to match
   the checkpoint.
2. Predicts on the whole val split (score floor 0.05), picks the F1-maximising threshold and
   freezes it.
3. Predicts on the whole test split.
4. Computes COCO mAP (no threshold), F1 and false alarms per image (frozen threshold).

Real boxes come straight from the manifest in original pixels, not from the resized dataset
targets, so nothing is clipped or dropped. It writes `test_metrics.json` next to the checkpoint.
That file holds the threshold and how it was chosen, the val F1 curve, all test metrics, the
torch version, git commit, device and checkpoint step. It also writes `test_examples.png`: 12 test
images, 9 with damage and 3 empty, the same seeded choice for every run. Real boxes are drawn in
white, predictions above the threshold in class colours. `--limit N` is for debugging only and
uses the first N images of each split.
**Tested:** `tests/test_evaluate.py` runs the whole script on CPU with a random-weight checkpoint,
128 px and 16 images per split, and checks the JSON fields and the figure.
**Smoke test on the overfit checkpoint (2026-11-28):**
`runs/run1_baseline_overfit16/last.pt`, RTX 4060, full val and test splits (1,001 images each),
about 1 minute.
- **Threshold:** chosen on val at 0.67, where val F1 = 0.038.
- **Test:** mAP 0.0017, AP50 0.0080, F1 0.022 (P 0.034, R 0.016; 23 TP / 652 FP), 0.65 false
  alarms per image on 398 empty images.
- **Per-class AP50:** D00 0.0025, D10 0.0143, D20 0.0046, D40 0.0106.

Near-zero is expected from a model trained on 16 images. The point was that the pipeline runs end
to end. In the figure the white real boxes sit on visible cracks, which confirms the original
coordinates are right. Four more runs gave identical numbers.
**Known issue:** the first of five runs printed a native Windows stack trace at the very end. The
frames (`Py_RunMain` -> `PyThread_tss_delete`) are in Python's shutdown, after the script's own
work. I couldn't reproduce it in 4 more runs, and it is not known whether that run wrote its
files. If it happens again, check that test_metrics.json has a fresh timestamp, or rerun with
`--num-workers 0`.

**README:** the evaluate command now uses `last.pt`.

**`--tag T` (2026-11-29):** writes `test_metrics_T.json` and `test_examples_T.png` instead of the
untagged names, so several checkpoints of one run can be evaluated without overwriting each
other. The JSON also records the tag. Tested by `test_evaluate_tag_writes_separate_files`
(tagged files appear, the untagged file does not).

## select_checkpoints.py
**What:** `python select_checkpoints.py` evaluates `step_3000.pt`, `step_6000.pt` and `last.pt`
of all five runs (15 evaluations) with evaluate.py, tags `step3000`, `step6000` and `last`.
Each checkpoint gets its own score threshold, picked on val exactly as before. For each run it
keeps the checkpoint with the highest **val** F1 (ties go to the later checkpoint) and reports
that checkpoint's test metrics.
**Why:** a later checkpoint is not always better. The choice uses val only, so the test split
stays untouched by any decision; the other checkpoints' test numbers are saved but not used.
**Writes:** `runs/<name>/test_metrics_<tag>.json` and `test_examples_<tag>.png` per checkpoint,
`runs/summary.json` and `runs/summary.md` (the summary table plus every checkpoint's val F1), and
the Results table in README.md. `--summary-only` rebuilds the summary from the saved JSON files;
`--skip-existing` skips checkpoints that already have one.
Each evaluation runs as its own `python evaluate.py --tag ...` process. The first version ran
all 15 in one process and hit CUDA out of memory on the 12th (Run 4 last.pt) on the 8 GB GPU,
as memory built up across evaluations; a fresh process per checkpoint releases it. The 11
finished results were kept (`--skip-existing`), since each one depends only on its checkpoint.
**Tested:** `tests/test_select_checkpoints.py`: the choice follows val F1 even when test F1 points
the other way, ties go to the later checkpoint, and filling the README replaces only the table
under `## Results`, leaving the run-config table above it alone (rows formatted as expected,
classes with no AP shown as n/a).

## configs/seeds/ and seed_spread.py
**What:** `configs/seeds/baseline_s43.yaml` and `baseline_s44.yaml` are copies of
`configs/baseline.yaml` with only `name` (`run1_baseline_s43`, `run1_baseline_s44`) and `seed`
changed. The five main configs are untouched and stay on seed 42. They live in a subfolder so
`tests/test_configs.py` (which globs `configs/*.yaml` and requires seed 42) keeps covering only
the five main runs.
`python seed_spread.py` takes Run 1 (seed 42) and the two seed copies through the same checkpoint
selection as `select_checkpoints.py` (best val F1 of step 3000 / 6000 / last; existing
`test_metrics_<tag>.json` files are reused). It then reports min, max, max - min and the sample
std (ddof=1, n=3) of test F1, AP50, per-class AP50 and false alarms per image. It writes
`runs/seed_spread.json` and `runs/seed_spread.md`.
**Why:** to tell which differences between Runs 1 to 5 are bigger than seed noise. With only 3
seeds the std is rough, so the range (max - min) is reported too.
**Note:** `select_checkpoints.py`'s per-run loop moved into `select_run()` so both scripts share
it; `--summary-only` gave a byte-identical `runs/summary.json` and README afterwards.
**Tested:** `tests/test_seed_spread.py`: each seed config equals the baseline apart from name and
seed, and the spread maths (min/max/range, sample std, a constant column, a missing AP gives None).
**Result (2026-11-29):** seeds 43 and 44 trained 9000 steps each with pinned memory off
(seed 42 had it on; speed only). All three seeds chose `last` (val F1 0.4687 / 0.4723 / 0.4802).
Test metrics across seeds 42 / 43 / 44, then range (max - min) and sample std:
- F1@0.5: 0.4455 / 0.4473 / 0.4362; range 0.0111, std 0.0060.
- AP50: 0.3618 / 0.3612 / 0.3460; range 0.0158, std 0.0089.
- D00 AP50: 0.3733 / 0.3596 / 0.3461; range 0.0273, std 0.0136.
- D10 AP50: 0.2744 / 0.2697 / 0.2680; range 0.0064, std 0.0033.
- D20 AP50: 0.5200 / 0.5107 / 0.5037; range 0.0163, std 0.0082.
- D40 AP50: 0.2794 / 0.3047 / 0.2662; range 0.0385, std 0.0196 (the noisiest).
- False alarms / image: 0.3015 / 0.2538 / 0.2663; range 0.0477, std 0.0247.

**What it means for Runs 2 to 5:** the drop in false alarms from adding empty roads (Run 3 0.131,
Run 5 0.123, against a baseline of 0.254 to 0.302) is far larger than seed noise and is real.
Run 3's AP50 (0.381) beats the best seed (0.362) by about one seed range, which is suggestive
but not solid. The F1 of Runs 2, 3 and 5 (0.446 to 0.453) is within or barely above the seed
range, so no F1 gain is claimed. Run 4's F1 (0.428) is below the range. D40 is too noisy to
read much into Run 4's 0.308 or Run 5's 0.318. Three seeds give only a rough noise estimate.

## docs/explainer.html
**What:** a single self-contained HTML page for the team before the final presentation. Open it
by double-clicking; it needs no internet (inline CSS and JS, the target-assignment figure is
embedded as base64). It follows one photo through the system: problem, data, model (with an SVG
diagram of tensor shapes at 640x640), target assignment, loss, the three fixes, training and
evaluation, results (main table, seed spread, a false-alarm bar chart with the seed range),
the rare-sampling class count, val-loss behaviour (line chart), problems we hit, and a repo map.
Reading time is about 15 minutes, computed from word counts.
**Questions:** 44 multiple-choice questions, 3-4 per section, of three kinds (why, what would
happen if, reading the results). Every option has its own explanation, and the option order is
shuffled each time. Five are marked "Likely Q&A" (no YOLO, F1 vs mAP, F1 below published work,
why the false-alarm drop is real, val loss rising while F1 improves). The final quiz shows 15
questions one at a time: those five plus ten drawn from different sections, then the score and
the sections to re-read. Nothing is stored; reloading starts over.
**Numbers:** taken from `runs/summary.json`, `runs/seed_spread.json`, `runs/*/log.csv`,
`runs/*.log`, `data/manifest.csv`, the configs and the code (shapes and parameter counts printed
from the model). Exceptions, labelled on the page: the class-count table comes from a one-off
scratch script; the published F1 range (0.54-0.70) was supplied by the team and is not measured
by us; the cuDNN crash is marked "not recorded" because no log or note describes it.
**Tested:** `tests/test_explainer.py`: no external resources; every question has 4 distinct
options, 4 explanations and a valid answer; each section has 3-4 questions and a source line;
the five professor topics are present; every number in the results and seed tables matches
`runs/summary.json` and `runs/seed_spread.json`; the embedded figure is byte-identical to
`runs/debug_targets/three_boxes.png`. Also checked by hand in headless Edge: light and dark
mode, both charts, and a scripted run through the 15-question final quiz (score and re-read
list shown, no JavaScript errors).

## scripts/compare_figures.py
**What:** `python scripts/compare_figures.py` makes side-by-side slide figures,
`runs/figures/compare_<n>.png`: Run 1 (`last.pt`, threshold 0.52) on the left and Run 3
(`step_6000.pt`, threshold 0.49) on the right. Each run's threshold is read from its
`test_metrics` file. Real boxes are green, drawn 3 px outside the box so they stay visible
under a matching prediction; predictions are red with class and score. Labels that would
overlap are nudged up.
**Picks (rules fixed before looking):**
- compare_1-3: empty test images where Run 1 has at least one box at or above its threshold and
  Run 3 has none. The 3 with the highest Run 1 top score were picked. 67 of the 398 empty test
  images qualified.
- compare_4-5: damage images where both runs match every real box (class, IoU > 0.5) and raise
  no extra box. The 2 with the most real boxes were picked. 86 of 603 damage images qualified.
**Result (2026-11-29):** compare_1 India_002267 (Run 1: D00 0.75), compare_2 Norway_005493
(D00 0.74), compare_3 Japan_013012 (D00 0.72); compare_4 United_States_003295 and compare_5
United_States_004550, each with 3 real boxes (2 D00, 1 D10) that both runs find.
Note: "false alarm" means no labelled damage. Some flagged spots may be faint, unlabelled
cracks. The US images are Google Street View photos and carry its watermark.
**Tested:** `tests/test_compare_figures.py`: both selection rules on hand-made predictions
(threshold edge cases, a wrong class, an extra box, a box below threshold, ordering) and that
`draw_pair` writes a two-panel image. The five real figures were checked by eye.

## slides/ (final presentation; not committed yet, pending team review)
**What:** `python slides/build_deck.py` writes `slides/Group4_Final.pptx`: 16 main slides (title,
team, problems, published baselines, data and metrics, architecture, zoom levels, target
assignment, how we differ, the three fixes, fair test, false-alarm headline, real vs noise,
examples, conclusion, questions) plus a divider and 6 backup slides (full results, seed spread,
hyperparameters, repeat-factor formula, training behaviour, bugs). Every slide has speaker notes
that start with a suggested speaker in brackets. Charts are native PowerPoint charts. Diagrams are
drawn as native shapes: the four `slides/assets/fig*.png` figures named in the brief did not exist
in the repo or on any branch.
`python slides/make_class_crops.py` (needs the dataset) writes the four class example crops in
`slides/assets/class_*.png`: train-split images with exactly one labelled box, picked by eye.
`build_deck.py` crops `three_boxes.png` and `compare_2-4.png` into `slides/assets/generated/`.
**Numbers:** read at build time from `runs/summary.json`, `runs/seed_spread.json`,
`runs/*/log.csv`, `runs/run1_baseline/test_metrics_last.json`, `configs/*.yaml` and
`data/manifest.csv` (split sizes, empty share, class shares, f_c and r_c). Facts no tracked file
holds are constants at the top of the script with their source: the repeat-factor class shares
and the 67 / 11 / 38 / 282 split of the empty test images (team brief, scratch counts), the
fallback counts (this file), and the published F1 scores (team brief). The script asserts that the
brief's baseline class shares equal the manifest's and that 67 + 11 + 38 + 282 = 398.
Two facts come from the team rather than a file (2026-12-01): the ORDDC 2024 winner is a single
YOLOv10 trained on pseudo-labels from larger models (Co-DETR, RTMDet), shown in its own category
and not counted in the 0.54-0.70 single-model range; and the cuDNN crash on backup slide A6
happened during the seed-43 baseline run (CUDNN_STATUS_EXECUTION_FAILED at about step 1,400). It
was the GPU in a bad state, not a code bug. The laptop was restarted and the run repeated with the
same seed, and it finished; the crashed run's log was overwritten, and `runs/run1_baseline_s43/log.csv`
shows the rerun reached step 9,000. "640 px" on slide 15 is `data.img_size: 640` in every config,
applied in `src/data/dataset.py` (long side resized at line 74, padded to a square at line 86).
**Why:** so the deck can be rebuilt after any edit or rerun without retyping numbers.
**Tested:** `tests/test_build_deck.py` builds the deck into a temp folder and checks the slide
count, a title and bracketed speaker notes on every slide, that the main notes take under 12
minutes at 150 words per minute, that the A1, A2 and slide 13 tables match `summary.json` and
`seed_spread.json`, the exact contribution wording, and that every shape is at least 0.3" from the
slide edges. Also checked by hand: every slide rendered to an image, and text fit measured with
Arial metrics, which is the worst case because Arial Narrow is narrower.

## Running the tests
`.venv/Scripts/python.exe -m pytest tests/` (or `python -m pytest tests/` in an activated venv).
