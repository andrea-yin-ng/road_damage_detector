# Road Damage Detection (DATA 255, Group 4)

An object detector we design ourselves to find cracks and potholes in everyday road photos.
Given a dashcam or phone image, the model draws a box around every piece of damage and names its type.

**Team:** Andrea Ng, Caner Akoglu, Tanya Shah, Uday Patel, Vedant Vilas Vartak

## What we are building

| Part | Choice |
|---|---|
| Data | RDD2022 (six countries, four classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole) |
| Backbone | ResNet-34 with ImageNet weights (the only pretrained piece) |
| Neck | Feature pyramid plus our strip block (written by us) |
| Head | Anchor-free, FCOS-style, focal loss (written by us) |
| Rule | No YOLO and no ready-made detector (no `torchvision.models.detection`) |

The three problems and the hypotheses tested in our ablations:

| Problem | Proposed change | Evaluation |
|---|---|---|
| Thin cracks are hard to see | Strip convolutions (1xk and kx1) in the neck | Compare crack AP50 (D00, D10) with baseline seed variation |
| Look-alikes (shadows, manholes, markings) cause false alarms | 25% empty-road images in every batch | Compare false alarms per image at validation-selected thresholds |
| Rare damage is under-learned | Repeat-factor sampling | Compare pothole and transverse-crack AP50; report decreases as well as increases |

Our strip block is inspired by the directional kernels in [StripRFNet](https://arxiv.org/abs/2510.16115).
It is a custom residual FPN block, rather than a reproduction of that paper's complete architecture.

## Experiments (one change per run, same data and seed)

| Run | Config | Strip block | Empty roads | Rare sampling |
|---|---|---|---|---|
| 1 | `configs/baseline.yaml` | no | no | no |
| 2 | `configs/strip.yaml` | **yes** | no | no |
| 3 | `configs/empty.yaml` | no | **25%** | no |
| 4 | `configs/rare.yaml` | no | no | **yes** |
| 5 | `configs/all.yaml` | yes | 25% | yes |

Run 1 trains on damage-containing images only, so Run 3 isolates the effect of adding empty roads.

## Setup

```bash
git clone https://github.com/andrea-yin-ng/road_damage_detector.git
cd road_damage_detector
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Colab, run the following in a notebook cell:

```python
!git clone https://github.com/andrea-yin-ng/road_damage_detector.git
%cd road_damage_detector
%pip install -r requirements.txt
```

Keep the dataset on the GPU machine, not in git.

## Data

1. Download RDD2022 from [Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) or the [GitHub repo](https://github.com/sekilab/RoadDamageDetector) and unzip it, e.g. to `/content/RDD2022`. Licence: CC BY-SA 4.0.
2. Build the manifest (everyone uses the same seed, so everyone gets the same slice and split):

```bash
python scripts/prepare_manifest.py --data-root /content/RDD2022 --out data/manifest.csv --seed 42
```

This samples a fixed slice of about 10,000 labeled images, drops `China_Drone` (its photos look straight down), splits 80/10/10 into train/val/test stratified by country, and prints:
- images per country and split
- damage boxes per class
- the fraction of empty images, which decides how Run 3 can work
- image frequency per class on the train split, needed to set the repeat-factor threshold

The official RDD2022 test labels are not public, so our test split comes from the labeled training data.
Consecutive dashcam frames can look alike, so a random split may leak slightly. This affects all runs equally and is noted as a limitation.

## Train and evaluate

```bash
python train.py --config configs/baseline.yaml
python evaluate.py --config configs/baseline.yaml --ckpt runs/run1_baseline/last.pt
```

Before any long run: overfit 16 images and check that loss goes near zero and the drawn predictions match the boxes.

## Metrics

All computed on the same held-out test split, in original image coordinates.

- **mAP@[.5:.95], AP50, per-class AP, APs/APm/APl** (COCO-style)
- **F1 at IoU 0.5** (the official challenge score). The score threshold is chosen on validation, frozen, then applied to test.
- **False alarms per image**: boxes on images with no labeled damage divided by the number of those images, at the same frozen threshold.

Note: "empty" means no labeled damage, so some of those images may contain unlabeled damage.
We also manually tag about 100 false-alarm crops (shadow, manhole, marking, tire mark, other) to show what actually causes them.

## Repo layout

```
configs/        one YAML per run (the only thing that differs between runs)
scripts/        prepare_manifest.py
src/data/       dataset, samplers (empty-road mixing, repeat-factor sampling)
src/model/      backbone, neck (FPN + strip block), head, detector
src/loss/       FCOS target assignment, focal / box losses
src/eval/       mAP, F1, false alarms per image
train.py        train one run from a config
evaluate.py     evaluate a checkpoint on the test split
data/  runs/    NOT in git (datasets, checkpoints, logs)
```

## Team workflow

- Do not push straight to `main`. Make a branch (`git checkout -b eval-script`), push it, open a pull request, and have one teammate glance at it.
- `main` must always run. `git pull` before you start each session.
- Never commit data, checkpoints, or `runs/` (they are in `.gitignore`; GitHub rejects files over 100 MB).
- Every run writes `runs/<name>/results.json` with the config, the seed, and `git rev-parse HEAD`, so any number can be traced to the exact code.

## Results

Same split, seed 42 and 9000 steps for every row. For each run, step 3000, step 6000 and last
(9000) were evaluated; the checkpoint with the best **val** F1 is reported, each with its own
score threshold picked on val. Test metrics are on the 1,001-image test split. Built by
`python select_checkpoints.py` (details in `runs/summary.md`). Run 5 is the rerun without
pinned memory (see NOTES.md).

| Run | Checkpoint | Val F1 | mAP@[.5:.95] | AP50 | F1@0.5 | D00 AP50 | D10 AP50 | D20 AP50 | D40 AP50 | False alarms / image |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 Baseline | last | 0.469 | 0.141 | 0.362 | 0.446 | 0.373 | 0.274 | 0.520 | 0.279 | 0.302 |
| 2 + Strip | last | 0.491 | 0.141 | 0.369 | 0.452 | 0.373 | 0.282 | 0.529 | 0.291 | 0.329 |
| 3 + Empty roads | 6000 | 0.486 | 0.148 | 0.381 | 0.446 | 0.401 | 0.280 | 0.538 | 0.304 | 0.131 |
| 4 + Rare sampling | last | 0.471 | 0.139 | 0.354 | 0.428 | 0.345 | 0.236 | 0.526 | 0.308 | 0.337 |
| 5 All three | last | 0.488 | 0.145 | 0.374 | 0.453 | 0.375 | 0.273 | 0.528 | 0.318 | 0.123 |

Baseline noise: Run 1 trained with seeds 42, 43 and 44 (`configs/seeds/`), each with the same
checkpoint selection (all three chose last). Only differences larger than this spread are claimed
as real. Built by `python seed_spread.py` (details in `runs/seed_spread.md`).

| Metric | seed 42 | seed 43 | seed 44 | min | max | max - min | std (n-1) |
|---|---|---|---|---|---|---|---|
| F1@0.5 | 0.446 | 0.447 | 0.436 | 0.436 | 0.447 | 0.011 | 0.006 |
| AP50 | 0.362 | 0.361 | 0.346 | 0.346 | 0.362 | 0.016 | 0.009 |
| D00 AP50 | 0.373 | 0.360 | 0.346 | 0.346 | 0.373 | 0.027 | 0.014 |
| D10 AP50 | 0.274 | 0.270 | 0.268 | 0.268 | 0.274 | 0.006 | 0.003 |
| D20 AP50 | 0.520 | 0.511 | 0.504 | 0.504 | 0.520 | 0.016 | 0.008 |
| D40 AP50 | 0.279 | 0.305 | 0.266 | 0.266 | 0.305 | 0.039 | 0.020 |
| False alarms / image | 0.302 | 0.254 | 0.266 | 0.254 | 0.302 | 0.048 | 0.025 |

Against that spread: adding empty roads (Runs 3 and 5) about halves false alarms per image
(0.131 and 0.123 vs 0.254-0.302), far outside seed noise. Run 3's AP50 (0.381) is above the best
seed by about one seed range; the F1 differences of Runs 2, 3 and 5 (0.446-0.453) are within or
barely above the seed range and are not claimed as real. Run 4's F1 (0.428) is below the range.
Three seeds only give a rough estimate of the noise.

- Run 4's D10 AP50 (0.236) is below the baseline seed range (0.268–0.274). Together with its lower F1, this is a negative result for repeat-factor sampling under this training schedule.

### What the experiments support

- **Empty-road training gives the clearest benefit.** Run 3 reduces false alarms per image from 0.302 to 0.131 (56.6%); Run 5 reaches 0.123 (59.3% below the seed-42 baseline). Both are below the full baseline seed range of 0.254–0.302. These comparisons use each model's validation-selected threshold; they do not establish performance at matched recall.
- **Strip-block gains are modest.** Run 2 leaves D00 AP50 unchanged at 0.373 and raises D10 AP50 from 0.274 to 0.282. Its F1 gain of 0.006 is smaller than the baseline seed spread of 0.011. Additional seeds for the strip model are needed before claiming a reliable improvement.
- **Rare sampling does not improve overall detection here.** Run 4 lowers F1 from 0.446 to 0.428 and D10 AP50 from 0.274 to 0.236. D40 AP50 rises from 0.279 to 0.308, only slightly above the baseline seed maximum of 0.305.
- **The combined run does not isolate individual effects.** Run 5 has the lowest reported false-alarm rate and an F1 of 0.453, but its F1 difference is smaller than the baseline seed spread. Its result does not show that all three changes independently help.

## Limitations

- Numbers are on our own split, so they are not directly comparable to official challenge F1 scores.
- Single slice of about 10,000 images; per-country per-class counts are too small to report (e.g. India has 68 transverse cracks in the whole training set).
- Possible leakage between neighbouring frames in a random split.
- Small compute budget, so short training schedules.

## References

- Arya et al., *RDD2022: A multi-national image dataset for automatic Road Damage Detection*, 2022. https://arxiv.org/abs/2209.08538
- Arya et al., *Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)*, 2022. https://arxiv.org/abs/2211.11362
- Maeda et al., *Road damage detection and classification using deep neural networks with smartphone images*, 2018. https://arxiv.org/abs/1801.09454
- Lin et al., *Focal Loss for Dense Object Detection*, 2017. https://arxiv.org/abs/1708.02002
- Zhi Tian, Chunhua Shen, Hao Chen, and Tong He. *FCOS: Fully Convolutional One-Stage Object Detection*. ICCV, 2019. https://arxiv.org/abs/1904.01355
- Agrim Gupta, Piotr Dollar, and Ross Girshick. *LVIS: A Dataset for Large Vocabulary Instance Segmentation*. CVPR, 2019. Repeat-factor sampling reference. https://openaccess.thecvf.com/content_CVPR_2019/html/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.html
- Jianhan Lin, Yuchu Qin, Shuai Gao, Yikang Rui, Jie Liu, and Yanjie Lv. *StripRFNet: A Strip Receptive Field and Shape-Aware Network for Road Damage Detection*. arXiv:2510.16115, 2025. https://arxiv.org/abs/2510.16115
