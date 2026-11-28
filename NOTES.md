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

## Running the tests
`.venv/Scripts/python.exe -m pytest tests/` (or `python -m pytest tests/` in an activated venv).
