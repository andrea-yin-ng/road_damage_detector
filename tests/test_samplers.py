"""The training loader must not use pinned memory (it crashed Run 5 on Windows in
CachingHostAllocator free()). Run: python -m pytest tests/test_samplers.py"""
import os

import yaml

from src.data.samplers import build_train_loader

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_train_loader_not_pinned():
    for name in ("baseline", "empty", "rare", "all"):          # plain, empty-mix, RFS, both
        with open(os.path.join(ROOT, "configs", f"{name}.yaml")) as f:
            cfg = yaml.safe_load(f)
        cfg["data"]["num_workers"] = 0                          # no worker start-up needed
        loader, _ = build_train_loader(cfg)
        assert loader.pin_memory is False, name


def test_val_and_eval_loaders_not_pinned(monkeypatch):
    import torch

    import evaluate as E
    import train as T
    with open(os.path.join(ROOT, "configs", "all.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["num_workers"] = 0
    assert T._loader_kwargs(cfg)["pin_memory"] is False         # val + overfit loaders in train.py

    seen = {}

    def fake_loader(*args, **kwargs):                           # record evaluate.py's settings
        seen.update(kwargs)
        return []
    monkeypatch.setattr(E, "DataLoader", fake_loader)
    E.predict_split(None, cfg, "val", torch.device("cpu"), 2, 0, limit=1)
    assert seen["pin_memory"] is False
