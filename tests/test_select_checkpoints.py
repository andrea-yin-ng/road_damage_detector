"""Checkpoint choice uses val F1 only; README table fill.
Run: python -m pytest tests/test_select_checkpoints.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import select_checkpoints as S


def _m(val_f1, test_f1, step):
    pc = {"D00": 0.1, "D10": 0.2, "D20": 0.3, "D40": None}
    return {"run_name": "r", "checkpoint_step": step, "score_threshold": 0.3,
            "val": {"at_threshold": {"f1": val_f1}},
            "test": {"coco": {"mAP": 0.05, "AP50": 0.12, "per_class_AP50": pc},
                     "f1_iou50": {"f1": test_f1, "precision": 0.4, "recall": 0.3},
                     "false_alarms": {"false_alarms_per_image": 0.25}}}


def test_choice_by_val_not_test():
    res = [("step3000", _m(0.30, 0.99, 3000)), ("step6000", _m(0.40, 0.10, 6000)),
           ("last", _m(0.35, 0.50, 9000))]
    assert S.choose_checkpoint(res)[0] == "step6000"             # best val, worst test


def test_tie_goes_to_later_checkpoint():
    res = [("step3000", _m(0.40, 0.1, 3000)), ("step6000", _m(0.40, 0.1, 6000)),
           ("last", _m(0.20, 0.1, 9000))]
    assert S.choose_checkpoint(res)[0] == "step6000"


def test_fill_readme_replaces_only_the_table():
    readme = "\r\n".join(["| Run | Config |", "|---|---|", "| 1 | `configs/baseline.yaml` |", "",
                          "## Results", "", "| Run | mAP | AP50 |", "|---|---|---|", "| 1 Baseline | | |",
                          "", "Baseline noise: keep me"])
    row = S.summary_row("1 Baseline", "step6000", _m(0.4, 0.2, 6000), {"step6000": 0.4})
    out = S.fill_readme(readme, [row], "\r\n")
    lines = out.split("\r\n")
    assert lines[:3] == ["| Run | Config |", "|---|---|", "| 1 | `configs/baseline.yaml` |"]  # other table kept
    lines = lines[4:]
    assert lines[:2] == ["## Results", ""] and lines[-1] == "Baseline noise: keep me"
    assert lines[2] == S.TABLE_HEADER[0]
    assert lines[4] == ("| 1 Baseline | 6000 | 0.400 | 0.050 | 0.120 | 0.200 | 0.100 | 0.200 | "
                        "0.300 | n/a | 0.250 |")
    assert len(lines) == 7
