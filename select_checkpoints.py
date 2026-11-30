"""Evaluate step_3000.pt, step_6000.pt and last.pt of all five runs; pick one per run on VAL.

    python select_checkpoints.py                 # all 15 evaluations, then the summary
    python select_checkpoints.py --summary-only  # rebuild the summary from the saved json files

For every checkpoint, evaluate.py picks its own score threshold on val (max F1) and writes
runs/<name>/test_metrics_<tag>.json (tag = step3000, step6000, last). For each run the checkpoint
with the highest VAL F1 is chosen (ties -> the later checkpoint). Test numbers play no part in
the choice; only the chosen checkpoint's test numbers are reported.

Writes runs/summary.json and runs/summary.md, and fills the Results table in README.md.
"""
import argparse
import json
import os
import subprocess
import sys

import yaml

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
RUNS = [("1 Baseline", "configs/baseline.yaml"),
        ("2 + Strip", "configs/strip.yaml"),
        ("3 + Empty roads", "configs/empty.yaml"),
        ("4 + Rare sampling", "configs/rare.yaml"),
        ("5 All three", "configs/all.yaml")]
CKPTS = [("step3000", "step_3000.pt"), ("step6000", "step_6000.pt"), ("last", "last.pt")]


def run_name(config):
    with open(config) as f:
        return yaml.safe_load(f)["name"]


def choose_checkpoint(results):
    """results: list of (tag, metrics dict) in training order. Highest val F1; ties -> later."""
    best = None
    for tag, m in results:
        f1 = m["val"]["at_threshold"]["f1"]
        if best is None or f1 >= best[1]["val"]["at_threshold"]["f1"]:
            best = (tag, m)
    return best


def summary_row(label, tag, m, all_val):
    t = m["test"]
    return {"run": label, "run_name": m["run_name"], "checkpoint": tag,
            "checkpoint_step": m["checkpoint_step"], "score_threshold": m["score_threshold"],
            "val_f1": m["val"]["at_threshold"]["f1"], "val_f1_all_checkpoints": all_val,
            "test_mAP": t["coco"]["mAP"], "test_AP50": t["coco"]["AP50"],
            "test_f1": t["f1_iou50"]["f1"], "test_precision": t["f1_iou50"]["precision"],
            "test_recall": t["f1_iou50"]["recall"],
            "test_per_class_AP50": t["coco"]["per_class_AP50"],
            "false_alarms_per_image": t["false_alarms"]["false_alarms_per_image"]}


def _f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def markdown_rows(rows):
    out = []
    for r in rows:
        step = "last" if r["checkpoint"] == "last" else str(r["checkpoint_step"])
        out.append(f"| {r['run']} | {step} | {_f(r['val_f1'])} | {_f(r['test_mAP'])} | "
                   f"{_f(r['test_AP50'])} | {_f(r['test_f1'])} | "
                   + " | ".join(_f(r["test_per_class_AP50"][c]) for c in CLASS_NAMES)
                   + f" | {_f(r['false_alarms_per_image'])} |")
    return out


TABLE_HEADER = ["| Run | Checkpoint | Val F1 | mAP@[.5:.95] | AP50 | F1@0.5 | D00 AP50 | "
                "D10 AP50 | D20 AP50 | D40 AP50 | False alarms / image |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]


def fill_readme(text, rows, nl="\n"):
    """Replace the first table under the '## Results' heading (header + its rows)."""
    lines = text.split(nl)
    head = lines.index("## Results")
    start = next(i for i in range(head, len(lines)) if lines[i].startswith("| Run |"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return nl.join(lines[:start] + TABLE_HEADER + markdown_rows(rows) + lines[end:])


def select_run(label, config, summary_only=False, skip_existing=False, device=None):
    """Evaluate one run's checkpoints (unless already done) and return the chosen summary row."""
    name = run_name(config)
    results = []
    for tag, fname in CKPTS:
        out = os.path.join("runs", name, f"test_metrics_{tag}.json")
        if not summary_only and not (skip_existing and os.path.exists(out)):
            # one process per checkpoint: GPU memory is fully released between evaluations
            # (15 in one process ran out of memory on the 8 GB laptop GPU)
            print(f"=== {name} {fname}", flush=True)
            cmd = [sys.executable, "-u", "evaluate.py", "--config", config,
                   "--ckpt", os.path.join("runs", name, fname), "--tag", tag]
            if device:
                cmd += ["--device", device]
            subprocess.run(cmd, check=True)
        with open(out) as f:
            results.append((tag, json.load(f)))
    tag, m = choose_checkpoint(results)
    all_val = {t: r["val"]["at_threshold"]["f1"] for t, r in results}
    print(f"{name}: val F1 " + ", ".join(f"{t} {v:.4f}" for t, v in all_val.items())
          + f" -> {tag}", flush=True)
    return summary_row(label, tag, m, all_val)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary-only", action="store_true", help="don't evaluate, just summarise")
    ap.add_argument("--skip-existing", action="store_true",
                    help="don't re-evaluate a checkpoint whose json already exists")
    ap.add_argument("--device", default=None)
    ap.add_argument("--readme", default="README.md")
    a = ap.parse_args(argv)

    rows = [select_run(label, config, a.summary_only, a.skip_existing, a.device)
            for label, config in RUNS]

    with open(os.path.join("runs", "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    md = ["Checkpoint chosen per run by best val F1 (its own val-chosen score threshold); "
          "test numbers are for that checkpoint only.", ""] + TABLE_HEADER + markdown_rows(rows)
    md += ["", "Val F1 of every checkpoint:", "",
           "| Run | step 3000 | step 6000 | last (9000) |", "|---|---|---|---|"]
    md += [f"| {r['run']} | " + " | ".join(_f(r["val_f1_all_checkpoints"][t], 4) for t, _ in CKPTS)
           + " |" for r in rows]
    with open(os.path.join("runs", "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    with open(a.readme, newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    with open(a.readme, "w", newline="") as f:
        f.write(fill_readme(text, rows, nl))
    print(f"wrote runs/summary.json, runs/summary.md and the Results table in {a.readme}")
    return rows


if __name__ == "__main__":
    main()
