"""docs/explainer.html: self-contained, well-formed questions, numbers match the run outputs.
Run: python -m pytest tests/test_explainer.py"""
import base64
import json
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAGE = os.path.join(ROOT, "docs", "explainer.html")
SECTIONS = ["problem", "data", "model", "targets", "loss", "fixes", "train", "results",
            "classcount", "behavior", "problems", "repo"]


@pytest.fixture(scope="module")
def html():
    with open(PAGE, encoding="utf-8") as f:
        return f.read()


@pytest.fixture(scope="module")
def quiz(html):
    m = re.search(r'<script type="application/json" id="quiz-data">(.*?)</script>', html, re.S)
    assert m, "quiz data block missing"
    return json.loads(m.group(1))


def _section(html, sec):
    i = html.index(f'<details class="sec" id="{sec}"')
    return html[i:html.index("</details>", i)]


def test_self_contained(html):
    assert not re.search(r'(src|href)\s*=\s*["\']https?:', html), "external resource"
    assert not re.search(r"@import|url\(\s*['\"]?https?:", html), "external CSS"
    assert "__" not in re.sub(r"__init__", "", html), "unfilled placeholder"


def test_questions_well_formed(quiz):
    assert len(quiz) >= 15
    for q in quiz:
        assert q["section"] in SECTIONS
        assert q["type"] in {"why", "whatif", "read"}
        assert len(q["options"]) == 4 and len(set(q["options"])) == 4
        assert len(q["why"]) == 4 and all(w.strip() for w in q["why"])  # every option explained
        assert q["answer"] in range(4)


def test_each_section_has_3_to_4_questions_and_a_source(html, quiz):
    for sec in SECTIONS:
        n = sum(q["section"] == sec for q in quiz)
        assert 3 <= n <= 4, (sec, n)
        body = _section(html, sec)
        assert 'class="src"' in body and f'data-section="{sec}"' in body, sec
    types = {q["type"] for q in quiz}
    assert types == {"why", "whatif", "read"}


def test_professor_questions(quiz):
    prof = [q["q"] for q in quiz if q["prof"]]
    assert len(prof) >= 5
    for key in ("YOLO", "F1 and mAP", "published", "false-alarm drop", "val loss"):
        assert any(key in t for t in prof), key


def test_results_numbers_match_summary(html):
    with open(os.path.join(ROOT, "runs", "summary.json")) as f:
        rows = json.load(f)
    table = _section(html, "results")
    for r in rows:
        for v in (r["test_f1"], r["test_AP50"], r["test_mAP"], r["false_alarms_per_image"],
                  r["val_f1"], *r["test_per_class_AP50"].values()):
            assert f"<td>{v:.3f}</td>" in table, (r["run"], v)


def test_seed_spread_matches(html):
    with open(os.path.join(ROOT, "runs", "seed_spread.json")) as f:
        spread = json.load(f)["spread"]
    table = _section(html, "results")
    for label, s in spread.items():
        assert f"{s['min']:.3f}–{s['max']:.3f}" in table, label
        for v in s["values"]:
            assert f"<td>{v:.3f}</td>" in table, (label, v)


def test_embedded_figure_is_the_real_one(html):
    with open(os.path.join(ROOT, "runs", "debug_targets", "three_boxes.png"), "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    assert f"data:image/png;base64,{b64}" in html
