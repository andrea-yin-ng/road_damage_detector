"""slides/build_deck.py: builds the deck; numbers match the run outputs; notes, titles and margins.
Run: python -m pytest tests/test_build_deck.py"""
import json
import os
import sys

import pytest

pptx = pytest.importorskip("pptx")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "slides"))
import build_deck  # noqa: E402

IN = 914400


@pytest.fixture(scope="module")
def deck(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("deck") / "deck.pptx")
    dk = build_deck.build(out)
    return dk, pptx.Presentation(out)


def _texts(slide):
    for sh in slide.shapes:
        if sh.has_text_frame:
            yield sh.text_frame.text
        if sh.has_table:
            for row in sh.table.rows:
                for c in row.cells:
                    yield c.text_frame.text


def test_slide_count_titles_and_notes(deck):
    dk, prs = deck
    assert len(prs.slides) == len(build_deck.SLIDES) == build_deck.N_MAIN + 7
    for i, s in enumerate(prs.slides, 1):
        assert s.shapes.title is not None and s.shapes.title.text_frame.text.strip()
        notes = s.notes_slide.notes_text_frame.text
        assert notes.startswith("[") and "]" in notes[:20]        # suggested speaker
        # the Questions slide (last main slide) only needs a one-line close
        assert len(notes.split()) >= (10 if i == build_deck.N_MAIN else 30), i


def test_main_talk_fits_12_minutes(deck):
    dk, _ = deck
    words = sum(v for k, v in dk.notes_words.items() if k <= build_deck.N_MAIN)
    assert words / 150 < 12, words


def test_results_tables_match_summary(deck):
    _, prs = deck
    with open(os.path.join(ROOT, "runs", "summary.json")) as f:
        rows = json.load(f)
    a1 = " | ".join(_texts(prs.slides[17]))                 # A1 full results
    for r in rows:
        for v in (r["val_f1"], r["test_mAP"], r["test_AP50"], r["test_f1"], r["test_precision"],
                  r["test_recall"], r["false_alarms_per_image"], *r["test_per_class_AP50"].values()):
            assert f"{v:.3f}" in a1, (r["run"], v)
    s13 = " | ".join(_texts(prs.slides[12]))
    for r in rows:
        assert f"{r['false_alarms_per_image']:.3f}" in s13


def test_seed_table_matches_spread(deck):
    _, prs = deck
    with open(os.path.join(ROOT, "runs", "seed_spread.json")) as f:
        sp = json.load(f)["spread"]
    a2 = " | ".join(_texts(prs.slides[18]))
    for v in sp.values():
        for x in v["values"] + [v["min"], v["max"], v["range"]]:
            assert f"{x:.3f}" in a2


def test_contributions_use_the_exact_wording(deck):
    _, prs = deck
    s2 = " ".join(_texts(prs.slides[1]))
    for who, rest in [("Andrea", ", data pipeline: repo setup and experiment configs"),
                      ("Tanya", ", model architecture: ResNet-34 backbone"),
                      ("Uday", ", training and evaluation (lead): target assignment"),
                      ("Caner and Vedant", " (with Uday): results analysis")]:
        assert who + rest in s2


def test_everything_inside_the_margins(deck):
    _, prs = deck
    W, H = prs.slide_width / IN, prs.slide_height / IN
    for i, s in enumerate(prs.slides, 1):
        for sh in s.shapes:
            x, y, w, h = sh.left / IN, sh.top / IN, sh.width / IN, sh.height / IN
            assert x >= 0.3 and y >= 0.3 and x + w <= W - 0.3 + 1e-6 and y + h <= H - 0.3 + 1e-6, \
                (i, sh.name, x, y, w, h)


def test_extra_facts_are_consistent():
    d = build_deck.load_data()           # asserts the brief's class shares match the manifest
    assert sum(build_deck.EXTRA_FACTS["empty_overlap"].values()) == d["n_test_empty"]
    e = build_deck.EXTRA_FACTS["empty_overlap"]
    run1_boxed = e["run1_only"] + e["both"]
    assert run1_boxed <= round(build_deck.run(d, 1)["false_alarms_per_image"] * d["n_test_empty"])
