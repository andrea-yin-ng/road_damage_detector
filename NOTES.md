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
the loader every epoch and starting fresh worker processes on Windows is slow. `pin_memory` is
only on when CUDA is available, which avoids a warning on CPU. Sampling is unchanged.

## Running the tests
`.venv/Scripts/python.exe -m pytest tests/` (or `python -m pytest tests/` in an activated venv).
