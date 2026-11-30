"""Side-by-side Run 1 vs Run 3 test images for the slides:  python scripts/compare_figures.py

Each run uses its chosen checkpoint and the score threshold frozen in its test_metrics file:
    Run 1  runs/run1_baseline/last.pt        threshold from test_metrics_last.json
    Run 3  runs/run3_empty/step_6000.pt      threshold from test_metrics_step6000.json

Picks (rules fixed in advance, applied to the whole test split):
  compare_1..3  empty test images (no labelled damage) where Run 1 has at least one box at or above
                its threshold and Run 3 has none; the 3 with the highest Run 1 top score.
  compare_4..5  damage images where BOTH runs detect every real box (same class, IoU > 0.5) and
                raise no extra box; the 2 with the most real boxes (ties -> lower image id).

Writes runs/figures/compare_<n>.png: left Run 1, right Run 3; real boxes green, predictions red
with class and score. Prints how many images qualified for each rule.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evaluate import load_model, predict_split                      # noqa: E402
from src.data.dataset import CLASS_NAMES                            # noqa: E402
from src.eval.metrics import match_predictions                      # noqa: E402

RUNS = [
    {"title": "Run 1: Baseline", "config": "configs/baseline.yaml",
     "ckpt": "runs/run1_baseline/last.pt", "metrics": "runs/run1_baseline/test_metrics_last.json"},
    {"title": "Run 3: + Empty roads", "config": "configs/empty.yaml",
     "ckpt": "runs/run3_empty/step_6000.pt", "metrics": "runs/run3_empty/test_metrics_step6000.json"},
]


def above(p, thr):
    """Predictions of one image with score >= thr (dict of numpy arrays)."""
    if p is None:
        return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, int)}
    k = np.asarray(p["scores"]) >= thr
    return {"boxes": np.asarray(p["boxes"])[k].reshape(-1, 4), "scores": np.asarray(p["scores"])[k],
            "labels": np.asarray(p["labels"])[k]}


def false_alarm_only_in_a(gts, preds_a, thr_a, preds_b, thr_b):
    """Empty images where run A has >= 1 box above its threshold and run B has none.
    Sorted by A's highest score (descending), ties -> lower id."""
    out = []
    for i, g in gts.items():
        if len(g["boxes"]):
            continue
        a, b = above(preds_a.get(i), thr_a), above(preds_b.get(i), thr_b)
        if len(a["scores"]) and not len(b["scores"]):
            out.append((-float(a["scores"].max()), i))
    return [i for _, i in sorted(out)]


def fully_correct(g, p, thr):
    """Every real box matched (class, IoU > 0.5) and no extra box above the threshold."""
    k = above(p, thr)
    _, is_tp, n_gt = match_predictions({0: k}, {0: g})
    return n_gt > 0 and int(is_tp.sum()) == n_gt and len(is_tp) == n_gt


def both_correct(gts, preds_a, thr_a, preds_b, thr_b):
    """Damage images where both runs are fully correct. Most real boxes first, ties -> lower id."""
    ids = [i for i, g in gts.items()
           if len(g["boxes"]) and fully_correct(g, preds_a.get(i), thr_a)
           and fully_correct(g, preds_b.get(i), thr_b)]
    return sorted(ids, key=lambda i: (-len(gts[i]["boxes"]), i))


def _font(size):
    from PIL import ImageFont
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_pair(path_img, gt, panels, out_path, width=800):
    """panels: list of (title, preds above threshold). Saves left/right panels side by side.
    Real boxes are drawn 3 px outside the box so they stay visible under a matching prediction."""
    from PIL import Image, ImageDraw
    img = Image.open(path_img).convert("RGB")
    s = width / img.width
    base = img.resize((width, round(img.height * s)))
    title_h, foot_h, gap, lab_h = 44, 34, 12, 22
    sheet = Image.new("RGB", (len(panels) * width + gap * (len(panels) - 1),
                              base.height + title_h + foot_h), "white")
    f_title, f_lab = _font(24), _font(18)
    for n, (title, p) in enumerate(panels):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for b, sc, lab in zip(p["boxes"], p["scores"], p["labels"]):
            d.rectangle([v * s for v in b], outline=(230, 0, 0), width=3)
        for b in gt["boxes"]:
            x0, y0, x1, y1 = (v * s for v in b)
            d.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=(0, 200, 0), width=3)
        placed = []
        for b, sc, lab in sorted(zip(p["boxes"], p["scores"], p["labels"]), key=lambda t: -t[1]):
            bb = [v * s for v in b]
            txt = f"{CLASS_NAMES[int(lab)]} {sc:.2f}"
            tw = d.textlength(txt, font=f_lab) + 8
            ty = bb[1] - lab_h - 2 if bb[1] >= lab_h + 2 else bb[3] + 2
            rect = [bb[0], ty, bb[0] + tw, ty + lab_h]
            while any(_overlaps(rect, r) for r in placed) and rect[1] > lab_h:
                rect[1] -= lab_h + 2; rect[3] -= lab_h + 2          # nudge up past other labels
            placed.append(rect)
            d.rectangle(rect, fill=(230, 0, 0))
            d.text((rect[0] + 4, rect[1] + 1), txt, fill="white", font=f_lab)
        x0 = n * (width + gap)
        sheet.paste(im, (x0, title_h))
        k = len(p["scores"])
        sub = f"{k} box{'es' if k != 1 else ''} above threshold"
        ImageDraw.Draw(sheet).text((x0 + 6, 8), f"{title}  ·  {sub}", fill="black", font=f_title)
    ImageDraw.Draw(sheet).text(
        (6, title_h + base.height + 7),
        "green = real damage (labelled)    red = prediction above the run's frozen threshold "
        "(class, score)", fill="black", font=f_lab)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="runs/figures")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    preds, thrs, gts, paths = [], [], None, None
    for r in RUNS:
        with open(r["config"]) as f:
            cfg = yaml.safe_load(f)
        with open(r["metrics"]) as f:
            thrs.append(json.load(f)["score_threshold"])
        model, _ = load_model(r["ckpt"], device)
        p, g, _, pa = predict_split(model, cfg, "test", device, cfg["train"]["batch_size"],
                                    cfg["data"].get("num_workers", 0))
        preds.append(p)
        gts, paths = g, pa
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fa = false_alarm_only_in_a(gts, preds[0], thrs[0], preds[1], thrs[1])
    ok = both_correct(gts, preds[0], thrs[0], preds[1], thrs[1])
    n_empty = sum(not len(g["boxes"]) for g in gts.values())
    n_dmg = len(gts) - n_empty
    print(f"thresholds: Run 1 {thrs[0]}, Run 3 {thrs[1]}")
    print(f"empty images with a Run 1 false alarm and none from Run 3: {len(fa)} of {n_empty}")
    print(f"damage images both runs get fully right: {len(ok)} of {n_dmg}")

    picks = [("false alarm only in Run 1", i) for i in fa[:3]] + \
            [("both correct", i) for i in ok[:2]]
    for n, (why, i) in enumerate(picks, 1):
        panels = [(f"{r['title']} (thr {t:.2f})", above(p.get(i), t))
                  for r, p, t in zip(RUNS, preds, thrs)]
        out = draw_pair(paths[i], gts[i], panels, os.path.join(a.out_dir, f"compare_{n}.png"))
        desc = ", ".join(f"{r['title'].split(':')[0]}: " +
                         (", ".join(f"{CLASS_NAMES[int(l)]} {s:.2f}"
                                    for s, l in zip(pp["scores"], pp["labels"])) or "none")
                         for r, (_, pp) in zip(RUNS, panels))
        real = ", ".join(CLASS_NAMES[int(l)] for l in gts[i]["labels"]) or "none"
        print(f"{out}: test image {i} {os.path.basename(paths[i])} ({why}); real: {real}; {desc}")


if __name__ == "__main__":
    main()
