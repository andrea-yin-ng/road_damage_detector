"""All five runs must train for the same number of steps (not epochs), same seed and manifest.
Run: python -m pytest tests/test_configs.py"""
import glob
import os

import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = ("baseline", "strip", "empty", "rare", "all")


def _cfgs():
    out = {}
    for n in NAMES:
        with open(os.path.join(ROOT, "configs", f"{n}.yaml")) as f:
            out[n] = yaml.safe_load(f)
    return out


def test_all_five_configs_exist():
    found = {os.path.splitext(os.path.basename(p))[0]
             for p in glob.glob(os.path.join(ROOT, "configs", "*.yaml"))}
    assert set(NAMES) <= found


def test_same_total_steps_no_epochs():
    cfgs = _cfgs()
    steps = {n: c["train"].get("total_steps") for n, c in cfgs.items()}
    assert all(isinstance(s, int) and s > 0 for s in steps.values()), steps
    assert len(set(steps.values())) == 1, steps
    for n, c in cfgs.items():
        assert "epochs" not in c["train"], n
        assert c["train"]["warmup_iters"] < c["train"]["total_steps"], n


def test_same_seed_manifest_and_batch():
    cfgs = _cfgs()
    assert {c["seed"] for c in cfgs.values()} == {42}
    assert {c["data"]["manifest"] for c in cfgs.values()} == {"data/manifest.csv"}
    assert len({c["train"]["batch_size"] for c in cfgs.values()}) == 1
