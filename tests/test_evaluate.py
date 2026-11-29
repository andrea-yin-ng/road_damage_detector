"""evaluate.py end-to-end smoke run on CPU with a random-weight checkpoint and a few images.
Run: python -m pytest tests/test_evaluate.py"""
import json
import os
import sys

import pytest
import torch
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import evaluate as E
from src.model.detector import RoadDamageDetector

HAVE_DATA = os.path.exists(os.path.join(ROOT, "data", "manifest.csv")) and \
    os.path.isdir(os.path.join(ROOT, "data", "RDD2022"))


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/manifest.csv and data/RDD2022")
def test_evaluate_smoke(tmp_path):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "baseline.yaml")))
    cfg["model"]["pretrained"] = False
    cfg["data"].update(img_size=128, num_workers=0)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    torch.manual_seed(0)
    ckpt = tmp_path / "last.pt"
    torch.save({"model": RoadDamageDetector(cfg).state_dict(), "config": cfg, "step": 7}, ckpt)

    res = E.main(["--config", str(cfg_path), "--ckpt", str(ckpt), "--device", "cpu",
                  "--limit", "16", "--batch-size", "4"])
    saved = json.load(open(tmp_path / "test_metrics.json"))
    assert saved["score_threshold"] == res["score_threshold"]
    assert 0.05 <= saved["score_threshold"] <= 0.95
    assert saved["torch"] == torch.__version__ and saved["checkpoint_step"] == 7
    assert saved["val"]["n_images"] == 16 and saved["test"]["n_images"] == 16
    t = saved["test"]
    for k in ("mAP", "AP50", "per_class_AP50"):
        assert k in t["coco"]
    assert 0.0 <= t["f1_iou50"]["f1"] <= 1.0
    assert t["false_alarms"]["n_empty_images"] >= 0
    assert os.path.getsize(tmp_path / "test_examples.png") > 0


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/manifest.csv and data/RDD2022")
def test_evaluate_tag_writes_separate_files(tmp_path):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "baseline.yaml")))
    cfg["model"]["pretrained"] = False
    cfg["data"].update(img_size=128, num_workers=0)
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    ckpt = tmp_path / "step_3000.pt"
    torch.save({"model": RoadDamageDetector(cfg).state_dict(), "config": cfg, "step": 3000}, ckpt)
    E.main(["--config", str(cfg_path), "--ckpt", str(ckpt), "--device", "cpu",
            "--limit", "8", "--batch-size", "4", "--tag", "step3000"])
    saved = json.load(open(tmp_path / "test_metrics_step3000.json"))
    assert saved["tag"] == "step3000" and saved["checkpoint_step"] == 3000
    assert os.path.getsize(tmp_path / "test_examples_step3000.png") > 0
    assert not os.path.exists(tmp_path / "test_metrics.json")          # untagged file untouched
