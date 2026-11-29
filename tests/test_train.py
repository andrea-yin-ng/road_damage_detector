"""train.py pieces + short end-to-end smoke runs on CPU (tiny images, a few steps).
Run: python -m pytest tests/test_train.py"""
import csv
import json
import math
import os
import sys

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Subset

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import train as T

HAVE_DATA = os.path.exists(os.path.join(ROOT, "data", "manifest.csv")) and \
    os.path.isdir(os.path.join(ROOT, "data", "RDD2022"))


def test_lr_factor_warmup_then_cosine_to_zero():
    w, n = 10, 110
    f = [T.lr_factor(s, w, n) for s in range(n + 1)]
    assert f[0] == pytest.approx(0.1) and f[w - 1] == pytest.approx(1.0)      # linear warmup
    assert all(a < b for a, b in zip(f[:w - 1], f[1:w]))
    assert f[w] == pytest.approx(1.0)
    assert f[w + 50] == pytest.approx(0.5)                                       # cosine midpoint
    assert all(a >= b for a, b in zip(f[w:], f[w + 1:]))
    assert f[n] == pytest.approx(0.0, abs=1e-12) and f[n - 1] < 1e-3


class _EpochBatches:
    """Batch sampler that records set_epoch calls; 3 batches per epoch."""
    def __init__(self):
        self.calls, self.epoch = [], 0

    def set_epoch(self, e):
        self.calls.append(e); self.epoch = e

    def __iter__(self):
        return iter([[0, 1], [2, 3], [4, 5]])

    def __len__(self):
        return 3


def test_step_batches_exact_steps_and_set_epoch():
    bs = _EpochBatches()
    loader = DataLoader(list(range(6)), batch_sampler=bs)
    got = list(T.step_batches(loader, 7))
    assert len(got) == 7
    assert [e for e, _ in got] == [0, 0, 0, 1, 1, 1, 2]
    assert bs.calls == [0, 1, 2]
    assert got[0][1].tolist() == [0, 1]


def test_step_batches_plain_shuffle_loader():
    loader = DataLoader(list(range(5)), batch_size=2, shuffle=True,
                        generator=torch.Generator().manual_seed(42), drop_last=True)
    assert len(list(T.step_batches(loader, 9))) == 9


def test_epochs_key_rejected(tmp_path):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "baseline.yaml")))
    cfg["train"]["epochs"] = 3
    with pytest.raises(ValueError):
        T.train(cfg, out_dir=str(tmp_path))


def _small_cfg(name, workers):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{name}.yaml")))
    cfg["model"]["pretrained"] = False
    cfg["data"].update(img_size=128, num_workers=workers)
    cfg["train"].update(batch_size=2, val_every=2, ckpt_every=2)
    return cfg


def _check_run(run_dir, steps):
    for f in ("last.pt", "step_2.pt", "log.csv", "results.json", "loss_curve.png"):
        assert os.path.exists(os.path.join(run_dir, f)), f
    rows = list(csv.DictReader(open(os.path.join(run_dir, "log.csv"))))
    assert [int(r["step"]) for r in rows] == list(range(1, steps + 1))
    assert all(math.isfinite(float(r["loss"])) for r in rows)
    assert [r["step"] for r in rows if r["val_loss"]] == [str(s) for s in range(2, steps + 1, 2)]
    res = json.load(open(os.path.join(run_dir, "results.json")))
    assert res["seed"] == 42 and res["total_steps"] == steps and "git_commit" in res
    assert res["config"]["train"]["total_steps"] == steps
    ck = torch.load(os.path.join(run_dir, "last.pt"), weights_only=False)
    assert ck["step"] == steps and "model" in ck
    return rows, res


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/manifest.csv and data/RDD2022")
def test_overfit_smoke_with_workers(tmp_path):
    """--overfit path, num_workers=2 (spawned workers on Windows), loader restarts every step."""
    run = T.train(_small_cfg("baseline", 2), overfit=2, steps=4, warmup=2,
                  out_dir=str(tmp_path), device="cpu", log_every=2)
    rows, res = _check_run(run, 4)
    assert os.path.basename(run) == "run1_baseline_overfit2"
    assert res["train_images"] == 2 and [r["epoch"] for r in rows] == ["0", "1", "2", "3"]
    assert os.path.exists(os.path.join(run, "overfit_pred.png"))


@pytest.mark.skipif(not HAVE_DATA, reason="needs data/manifest.csv and data/RDD2022")
def test_full_pipeline_smoke_run5(tmp_path, monkeypatch):
    """Run 5 config (empty-mix + repeat-factor batch sampler); val cut to 4 images for speed."""
    real = T.build_val_loader
    monkeypatch.setattr(T, "build_val_loader", lambda cfg, ds=None: real(
        cfg, Subset(T.build_dataset(cfg, "val", only_damage=False), range(4))))
    run = T.train(_small_cfg("all", 0), steps=4, warmup=2, out_dir=str(tmp_path),
                  device="cpu", log_every=2)
    _check_run(run, 4)
