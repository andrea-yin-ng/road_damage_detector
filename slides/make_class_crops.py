"""One example training photo per damage class, for slide 3:  python slides/make_class_crops.py

Needs the RDD2022 images under data/RDD2022 (not in git); the four crops it writes are committed in
slides/assets/, so build_deck.py runs without the dataset.

Each pick is a train-split image with exactly one labelled box (so the drawn box is the only label),
chosen by eye from a seeded shortlist of such images for being clearly visible. The crop keeps the
box plus road around it at 4:3, and draws the ground-truth box in road-paint yellow.
"""
import json
import os

import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PICKS = {  # class -> image file name (train split, one labelled box)
    "D00": "United_States_001025.jpg",
    "D10": "Japan_008161.jpg",
    "D20": "Japan_012176.jpg",
    "D40": "Japan_002510.jpg",
}
OUT_W, OUT_H = 960, 720
YELLOW = (242, 194, 48)


def crop_box(box, w, h, pad=0.9, min_frac=0.55):
    """4:3 window around box (xyxy), padded, at least min_frac of the image width, inside the image."""
    x0, y0, x1, y1 = box
    cw = max((x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad) * 4 / 3, w * min_frac)
    cw = min(cw, w, h * 4 / 3)
    ch = cw * 3 / 4
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - cw / 2, 0), w - cw)
    top = min(max(cy - ch / 2, 0), h - ch)
    return left, top, left + cw, top + ch


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "manifest.csv"))
    df["file"] = df["image"].str.replace("\\", "/", regex=False).map(os.path.basename)
    os.makedirs(os.path.join(ROOT, "slides", "assets"), exist_ok=True)
    for cls, name in PICKS.items():
        row = df[df["file"] == name].iloc[0]
        assert row["split"] == "train", name
        boxes = json.loads(row["boxes"])
        assert len(boxes) == 1 and boxes[0]["cls"] == cls, name
        img = Image.open(os.path.join(ROOT, "data", "RDD2022",
                                      row["image"].replace("\\", "/"))).convert("RGB")
        c = crop_box(boxes[0]["xyxy"], img.width, img.height)
        s = OUT_W / (c[2] - c[0])
        out = img.crop(tuple(round(v) for v in c)).resize((OUT_W, OUT_H), Image.LANCZOS)
        x0, y0, x1, y1 = boxes[0]["xyxy"]
        ImageDraw.Draw(out).rectangle([(x0 - c[0]) * s, (y0 - c[1]) * s, (x1 - c[0]) * s,
                                       (y1 - c[1]) * s], outline=YELLOW, width=7)
        path = os.path.join(ROOT, "slides", "assets", f"class_{cls}.png")
        out.save(path)
        print(path, name, row["country"])


if __name__ == "__main__":
    main()
