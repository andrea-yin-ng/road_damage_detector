"""Manifest paths are written with Windows backslashes; the dataset must still find the image.
Run: python -m pytest tests/test_dataset_paths.py"""
import json
import os
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.dataset import RoadDamageDataset


def _fake_manifest(tmp_path):
    img_dir = tmp_path / "root" / "Japan" / "train" / "images"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (100, 50), (10, 20, 30)).save(img_dir / "Japan_000001.jpg")
    return pd.DataFrame([{
        "image": "Japan\\train\\images\\Japan_000001.jpg",   # backslashes, as in data/manifest.csv
        "country": "Japan", "width": 100, "height": 50, "has_damage": 1,
        "boxes": json.dumps([{"cls": "D40", "xyxy": [10.0, 10.0, 30.0, 20.0]}]),
        "n_D00": 0, "n_D10": 0, "n_D20": 0, "n_D40": 1, "split": "train",
    }])


def test_image_path_uses_forward_slashes(tmp_path):
    ds = RoadDamageDataset(_fake_manifest(tmp_path), str(tmp_path / "root"), "train")
    p = ds.image_path("Japan\\train\\images\\Japan_000001.jpg")
    # check the manifest part only (os.path.join may add "\\" before it on Windows); this
    # catches the bug on any OS, while the load test below only fails on Linux / Colab.
    assert p.endswith("Japan/train/images/Japan_000001.jpg"), p
    assert os.path.exists(p)


def test_loads_image_from_backslash_manifest(tmp_path):
    ds = RoadDamageDataset(_fake_manifest(tmp_path), str(tmp_path / "root"), "train",
                           img_size=64, train=False)
    x, t = ds[0]
    assert x.shape == (3, 64, 64)
    assert t["orig_size"] == (50, 100)
    assert t["labels"].tolist() == [3]
    assert t["boxes"].shape == (1, 4)
