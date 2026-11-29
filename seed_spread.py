"""Seed-to-seed spread of the baseline:  python seed_spread.py

Uses Run 1 (seed 42, configs/baseline.yaml) and its two copies with seeds 43 and 44
(configs/seeds/baseline_s43.yaml, baseline_s44.yaml). Each run goes through the same checkpoint
selection as select_checkpoints.py: step 3000, step 6000 and last are evaluated (skipped if their
test_metrics_<tag>.json already exists), and the one with the best VAL F1 is kept.

Across the three chosen checkpoints it reports min, max, max - min and the sample standard
deviation (ddof=1, n=3) of test F1, AP50, per-class AP50 and false alarms per image.
Writes runs/seed_spread.json and runs/seed_spread.md.
"""
import argparse
import json
import os

import numpy as np

from select_checkpoints import CLASS_NAMES, select_run

SEED_RUNS = [("Baseline seed 42", "configs/baseline.yaml"),
             ("Baseline seed 43", "configs/seeds/baseline_s43.yaml"),
             ("Baseline seed 44", "configs/seeds/baseline_s44.yaml")]
METRICS = ([("F1@0.5", "test_f1"), ("AP50", "test_AP50")]
           + [(f"{c} AP50", ("test_per_class_AP50", c)) for c in CLASS_NAMES]
           + [("False alarms / image", "false_alarms_per_image")])


def _get(row, key):
    return row[key[0]][key[1]] if isinstance(key, tuple) else row[key]


def spread(rows):
    """rows: chosen summary rows, one per seed -> {metric: {values, min, max, range, std}}."""
    out = {}
    for label, key in METRICS:
        vals = [_get(r, key) for r in rows]
        if any(v is None for v in vals):
            out[label] = {"values": vals, "min": None, "max": None, "range": None, "std": None}
            continue
        v = np.asarray(vals, float)
        out[label] = {"values": [float(x) for x in v], "min": float(v.min()), "max": float(v.max()),
                      "range": float(v.max() - v.min()),
                      "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    rows = [select_run(label, cfg, skip_existing=True, device=a.device) for label, cfg in SEED_RUNS]
    sp = spread(rows)
    with open(os.path.join("runs", "seed_spread.json"), "w") as f:
        json.dump({"runs": rows, "spread": sp, "std": "sample std, ddof=1"}, f, indent=2)

    f4 = lambda v: "n/a" if v is None else f"{v:.4f}"
    md = ["Baseline seed spread (each seed: checkpoint chosen by best val F1; test metrics).", "",
          "| Seed | Checkpoint | Val F1 |", "|---|---|---|"]
    md += [f"| {r['run']} | {r['checkpoint']} | {r['val_f1']:.4f} |" for r in rows]
    md += ["", "| Metric | seed 42 | seed 43 | seed 44 | min | max | max - min | std (ddof=1) |",
           "|---|---|---|---|---|---|---|---|"]
    for label, s in sp.items():
        md.append(f"| {label} | " + " | ".join(f4(v) for v in s["values"])
                  + f" | {f4(s['min'])} | {f4(s['max'])} | {f4(s['range'])} | {f4(s['std'])} |")
    with open(os.path.join("runs", "seed_spread.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote runs/seed_spread.json and runs/seed_spread.md")
    return sp


if __name__ == "__main__":
    main()
