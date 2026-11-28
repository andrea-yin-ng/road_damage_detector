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

## Running the tests
`.venv/Scripts/python.exe -m pytest tests/` (or `python -m pytest tests/` in an activated venv).
