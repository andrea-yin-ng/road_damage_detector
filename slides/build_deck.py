"""Build the final presentation:  python slides/build_deck.py   ->  slides/Group4_Final.pptx

Every result number is read from the run outputs, never typed in:
    runs/summary.json        main results table (one row per run, checkpoint chosen by val F1)
    runs/seed_spread.json    baseline seeds 42 / 43 / 44
    runs/<run>/log.csv       validation loss per 1,000 steps (appendix A5)
    configs/baseline.yaml    hyperparameters (appendix A3)
    data/manifest.csv        split sizes, empty-image share, class shares, repeat factors
The few facts that no tracked file holds are constants in EXTRA_FACTS / PUBLISHED below, each with
its source. Images: slides/assets/class_*.png (made by make_class_crops.py, needs the dataset),
runs/debug_targets/three_boxes.png and runs/figures/compare_2..4.png (cropped here into
slides/assets/generated/). Diagrams are drawn as native shapes, charts are native PowerPoint charts.

Needs python-pptx, Pillow and PyYAML. Rebuild after any edit; the .pptx is a build product.
"""
import csv
import json
import math
import os

import yaml
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.chart.datalabel import DataLabels
from pptx.enum.chart import (XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION,
                             XL_TICK_MARK)
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ASSETS = os.path.join(ROOT, "slides", "assets")
GEN = os.path.join(ASSETS, "generated")
OUT = os.path.join(ROOT, "slides", "Group4_Final.pptx")

# ---------------------------------------------------------------- style (progress-checkup deck)
CHARCOAL, PAPER = "1E2124", "F3F0E8"
YELLOW, INK, GREY = "F2C230", "8A6100", "6A6F75"
LANE_LIGHT = "D6CFBF"
CARD, CARD_LINE, TINT = "FFFDF8", "E2DCCD", "E8E3D6"
PRETRAINED_FILL = "D9D5CC"
GREEN, RED = "2E9E44", "D62828"
HEAD, BODY = "Arial Narrow", "Arial"
W, H = 13.333, 7.5
X0, XR = 0.75, 12.83            # content left / right edge (0.5" right margin)

# ---------------------------------------------------------------- facts not in any tracked file
EXTRA_FACTS = {
    # one epoch of the real training loader, seed 42 (scratch count_epoch_boxes.py; the baseline
    # column equals the manifest's train-box shares, which build() re-checks)
    "rfs_class_share": {"D00": 42.2, "D10": 20.7, "D20": 19.7, "D40": 17.4},
    # the 398 test images with no labelled damage, each run at its frozen threshold
    # (Run 1 last.pt 0.52, Run 3 step_6000.pt 0.49); 67 is also in NOTES.md (compare_figures)
    "empty_overlap": {"run1_only": 67, "run3_only": 11, "both": 38, "neither": 282},
    # nearest-cell fallback, train split (NOTES.md, src/loss/targets.py section)
    "fallback": {"before_n": 266, "after_n": 15, "boxes": 11661, "before_pct": 2.3, "after_pct": 0.1},
    # three_boxes.png panel headers (positives per level) and NOTES.md
    "three_boxes_pos": {"P3": 35, "P4": 20, "P5": 6},
    # tensor shapes printed from RoadDamageDetector at 640x640 (docs/explainer.html, section 3)
    "cells_per_image": 8525,
    # training photos in published work (team brief)
    "published_train_images": "about 38k",
}
PUBLISHED = [  # (label, F1, kind) from the team brief; single models are 0.54-0.70
    ("GRDDC 2020 · single Faster R-CNN", 0.54, "single"),
    ("RDD-YOLO 2024 · modified YOLOv8", 0.70, "single"),
    ("Pham et al. 2024 · two YOLOv7 models", 0.70, "ensemble"),
    ("CRDDC 2022 winner · ensemble", 0.77, "ensemble"),
    # single YOLOv10 trained with pseudo-labels from larger models (Co-DETR, RTMDet), per the
    # winner's own write-up (team, 2026-12-01): a single model, but not counted in the 0.54-0.70
    ("ORDDC 2024 · challenge winner (single YOLOv10 + pseudo-labels)", 0.86, "winner"),
]
CLASSES = ["D00", "D10", "D20", "D40"]
CLASS_NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack",
               "D20": "Alligator crack", "D40": "Pothole"}
CLASS_HINT = {"D00": "runs along the road", "D10": "runs across the road",
              "D20": "a web, like reptile skin", "D40": "a hole in the surface"}
OWNERS = {"all": "All five", "cv": "Caner & Vedant", "andrea": "Andrea", "tanya": "Tanya",
          "uday": "Uday", "andrea_uday": "Andrea · Uday", "tanya_cv": "Tanya · Caner & Vedant",
          "tanya_andrea": "Tanya · Andrea", "results": "Uday · Caner & Vedant"}


# ================================================================ data
def load_data():
    d = {}
    with open(os.path.join(ROOT, "runs", "summary.json")) as f:
        d["runs"] = json.load(f)
    with open(os.path.join(ROOT, "runs", "seed_spread.json")) as f:
        sp = json.load(f)
    d["seed"], d["seed_rows"] = sp["spread"], sp["runs"]
    with open(os.path.join(ROOT, "configs", "baseline.yaml")) as f:
        d["cfg"] = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs", "rare.yaml")) as f:
        d["rfs_t"] = yaml.safe_load(f)["sampling"]["rfs_threshold"]
    d["val"] = {}
    for name in ("run1_baseline", "run3_empty"):
        with open(os.path.join(ROOT, "runs", name, "log.csv")) as f:
            d["val"][name] = [(int(r["step"]), float(r["val_loss"]), float(r["val_cls"]))
                              for r in csv.DictReader(f) if r.get("val_loss")]
    with open(os.path.join(ROOT, "runs", "run1_baseline", "test_metrics_last.json")) as f:
        tm = json.load(f)
    d["n_test_empty"] = tm["test"]["false_alarms"]["n_empty_images"]
    d["n_test"] = tm["test"]["n_images"]

    split = {s: [0, 0] for s in ("train", "val", "test")}      # [with damage, without]
    img_with = {c: 0 for c in CLASSES}
    boxes = {c: 0 for c in CLASSES}
    n_dmg_train = 0
    with open(os.path.join(ROOT, "data", "manifest.csv"), newline="") as f:
        for r in csv.DictReader(f):
            dmg = r["has_damage"] == "1"
            split[r["split"]][0 if dmg else 1] += 1
            if r["split"] == "train" and dmg:
                n_dmg_train += 1
                for c in CLASSES:
                    n = int(r["n_" + c])
                    boxes[c] += n
                    img_with[c] += n > 0
    d["split"] = split
    d["n_images"] = sum(sum(v) for v in split.values())
    d["n_empty"] = sum(v[1] for v in split.values())
    tot = sum(boxes.values())
    d["train_boxes"] = tot
    d["base_share"] = {c: 100 * boxes[c] / tot for c in CLASSES}
    t = d["rfs_t"]
    d["f_c"] = {c: img_with[c] / n_dmg_train for c in CLASSES}
    d["r_c"] = {c: max(1.0, math.sqrt(t / d["f_c"][c])) for c in CLASSES}
    # the brief's baseline shares must match the manifest
    for c, v in {"D00": 47.0, "D10": 20.3, "D20": 19.7, "D40": 12.9}.items():
        assert round(d["base_share"][c], 1) == v, (c, d["base_share"][c])
    assert tot == EXTRA_FACTS["fallback"]["boxes"]
    assert d["n_test_empty"] == sum(EXTRA_FACTS["empty_overlap"].values())
    return d


def run(d, n):
    return d["runs"][n - 1]


def f3(v):
    return f"{v:.3f}"


def rng(s):
    return f"{s['min']:.3f}–{s['max']:.3f}"


# ================================================================ generated images
def make_images(d):
    os.makedirs(GEN, exist_ok=True)
    out = {}
    # target assignment: P3, P4, P5 panels of three_boxes.png, cropped to the boxes
    tb = Image.open(os.path.join(ROOT, "runs", "debug_targets", "three_boxes.png")).convert("RGB")
    for i, lvl in enumerate(["P3", "P4", "P5"]):
        p = os.path.join(GEN, f"assign_{lvl}.png")
        tb.crop((i * 640 + 60, 60, i * 640 + 300, 520)).save(p)
        out["assign_" + lvl] = p
    # comparison figures: the same 2:1 window around the boxes from each run's panel, so the
    # in-image labels stay legible; native slide text replaces the figure's own title and legend.
    # Windows are (x0, y0, x1, y1) in the left panel's figure pixels; the right panel starts 812 px
    # further right (800 px panel + 12 px gap, scripts/compare_figures.py).
    windows = {2: (100, 147, 700, 447), 3: (0, 470, 640, 790), 4: (60, 500, 620, 780)}
    for n, (x0, y0, x1, y1) in windows.items():
        im = Image.open(os.path.join(ROOT, "runs", "figures", f"compare_{n}.png")).convert("RGB")
        for suffix, off in (("run1", 0), ("run3", 812)):
            p = os.path.join(GEN, f"compare_{n}_{suffix}.png")
            im.crop((x0 + off, y0, x1 + off, y1)).save(p)
            out[f"compare_{n}_{suffix}"] = p
    # zoom levels: one training photo with each level's grid drawn to scale (640 px wide)
    base = Image.open(os.path.join(ASSETS, "class_D10.png")).convert("RGB")
    k = base.width / 640
    for lvl, stride in zip(["P3", "P4", "P5", "P6", "P7"], [8, 16, 32, 64, 128]):
        im = base.copy()
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        step = stride * k
        x = 0.0
        while x <= im.width:
            dr.line([(x, 0), (x, im.height)], fill=(242, 194, 48, 200), width=2 if stride > 8 else 1)
            x += step
        y = 0.0
        while y <= im.height:
            dr.line([(0, y), (im.width, y)], fill=(242, 194, 48, 200), width=2 if stride > 8 else 1)
            y += step
        im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
        p = os.path.join(GEN, f"grid_{lvl}.png")
        im.save(p)
        out["grid_" + lvl] = p
    return out


# ================================================================ drawing helpers
def rgb(h):
    return RGBColor.from_string(h)


def _alpha(fill_elm_parent, pct_opaque):
    """Add transparency to the solid fill colour of a shape (pct_opaque 0-100)."""
    clr = fill_elm_parent.find(".//" + qn("a:srgbClr"))
    a = OxmlElement("a:alpha")
    a.set("val", str(int(pct_opaque * 1000)))
    clr.append(a)


def box(slide, x, y, w, h, fill=None, line=None, radius=None, line_w=1.0, dash=False, name=None,
        alpha=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            _alpha(shp._element.spPr, alpha)
    else:
        shp.fill.background()
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    if name:
        shp.name = name
    return shp


def oval(slide, x, y, d, fill):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def line(slide, x1, y1, x2, y2, color, width=1.5, dash=False, arrow=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2),
                                   Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow:
        ln = c.line._get_or_add_ln()
        t = OxmlElement("a:tailEnd")
        t.set("type", "triangle")
        t.set("w", "med")
        t.set("h", "med")
        ln.append(t)
    return c


def text(slide, x, y, w, h, paras, size=16, color=CHARCOAL, font=BODY, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.0, space_after=0, line_spacing=None,
         name=None):
    """paras: str, or list of paragraphs; a paragraph is a str, a dict {t|runs, size, bold, color,
    font, align, space_after, bullet}, and runs are (text, {opts}) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = {"t": p}
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p.get("align", align)
        sa = p.get("space_after", space_after)
        if sa:
            para.space_after = Pt(sa)
        if line_spacing:
            para.line_spacing = line_spacing
        if p.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.22))))
            pPr.set("indent", str(-int(Inches(0.22))))
            bu = OxmlElement("a:buChar")
            bu.set("char", "•")
            pPr.append(bu)
        runs = p.get("runs") or [(p.get("t", ""), {})]
        for rt, ro in runs:
            r = para.add_run()
            r.text = rt
            fnt = r.font
            fnt.name = ro.get("font", p.get("font", font))
            fnt.size = Pt(ro.get("size", p.get("size", size)))
            fnt.bold = ro.get("bold", p.get("bold", bold))
            fnt.italic = ro.get("italic", False)
            fnt.color.rgb = rgb(ro.get("color", p.get("color", color)))
    if name:
        tb.name = name
    return tb


def picture(slide, path, x, y, w=None, h=None, name=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)
    if name:
        pic.name = name
        pic._element.nvPicPr.cNvPr.set("descr", name)
    return pic


def table(slide, x, y, w, col_w, rows, size=14, header_fill=CHARCOAL, header_color=PAPER,
          row_h=0.42, fills=None, colors=None, bolds=None, aligns=None, name=None):
    """rows: list of lists of str; first row is the header. fills/colors/bolds: {(r, c): value}."""
    n_r, n_c = len(rows), len(rows[0])
    gf = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
    if name:
        gf.name = name
    tbl = gf.table
    tbl.first_row = True
    tbl.horz_banding = False
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(n_r):
        tbl.rows[i].height = Inches(row_h)
        for j in range(n_c):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            fill = (fills or {}).get((i, j), header_fill if i == 0 else (CARD if i % 2 else PAPER))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            para.alignment = (aligns or {}).get(j, PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
            r = para.add_run()
            r.text = rows[i][j]
            r.font.name = BODY
            r.font.size = Pt(size)
            r.font.bold = (bolds or {}).get((i, j), i == 0)
            r.font.color.rgb = rgb((colors or {}).get((i, j), header_color if i == 0 else CHARCOAL))
    return gf


# ---------------------------------------------------------------- charts
def style_axis(ax, title=None, size=13, gridlines=False, visible=True):
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.name = BODY
    ax.tick_labels.font.color.rgb = rgb(GREY)
    ax.format.line.color.rgb = rgb(CARD_LINE)
    ax.major_tick_mark = XL_TICK_MARK.NONE
    ax.minor_tick_mark = XL_TICK_MARK.NONE
    ax.has_major_gridlines = gridlines
    if gridlines:
        ax.major_gridlines.format.line.color.rgb = rgb(CARD_LINE)
        ax.major_gridlines.format.line.width = Pt(0.75)
    if title:
        ax.has_title = True
        tf = ax.axis_title.text_frame
        tf.text = title
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)
                r.font.bold = False
                r.font.name = BODY
                r.font.color.rgb = rgb(GREY)
    ax.visible = visible


def add_chart(slide, kind, x, y, w, h, cats, series, colors, name=None, legend=None, labels=True,
              fmt="0.000", label_size=13, label_pos=None):
    cd = CategoryChartData()
    cd.categories = cats
    for s_name, vals in series:
        cd.add_series(s_name, vals, number_format=fmt)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name:
        gf.name = name
    ch = gf.chart
    ch.font.name = BODY
    ch.font.size = Pt(13)
    ch.font.color.rgb = rgb(GREY)
    ch.has_title = False
    ch.has_legend = legend is not None
    if legend is not None:
        ch.legend.position = legend
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(13)
        ch.legend.font.color.rgb = rgb(CHARCOAL)
    plot = ch.plots[0]
    for s, col in zip(plot.series, colors):
        fill = s.format.fill
        if kind in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE):
            s.format.line.color.rgb = rgb(col)
            s.format.line.width = Pt(2.25)
            s.smooth = False
            if kind == XL_CHART_TYPE.LINE_MARKERS:
                s.marker.size = 8
                s.marker.format.fill.solid()
                s.marker.format.fill.fore_color.rgb = rgb(col)
                s.marker.format.line.color.rgb = rgb(col)
        else:
            fill.solid()
            fill.fore_color.rgb = rgb(col)
            s.invert_if_negative = False
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = fmt
        dl.number_format_is_linked = False
        dl.font.size = Pt(label_size)
        dl.font.color.rgb = rgb(CHARCOAL)
        if label_pos is not None:
            dl.position = label_pos
    return gf


def tick_skip(ax, n=1):
    """Show every n-th category label (stops PowerPoint from hiding labels in small charts)."""
    for tag in ("c:tickLblSkip", "c:tickMarkSkip"):
        old = ax._element.find(qn(tag))
        if old is not None:
            ax._element.remove(old)
        e = OxmlElement(tag)
        e.set("val", str(n))
        ax._element.append(e)


def series_labels(series, position, fmt="0.000", size=12):
    """Data labels for one series only, at its own position (avoids collisions between series)."""
    dls = DataLabels(series._element.get_or_add_dLbls())
    dls.show_value = True
    dls.number_format = fmt
    dls.number_format_is_linked = False
    dls.position = position
    dls.font.size = Pt(size)
    dls.font.color.rgb = rgb(CHARCOAL)


def manual_plot_layout(chart, x, y, w, h):
    """Fix the inner plot area (fractions of the chart frame), so overlays can be placed exactly."""
    pa = chart._chartSpace.chart.plotArea
    old = pa.find(qn("c:layout"))
    if old is not None:
        pa.remove(old)
    lay = OxmlElement("c:layout")
    ml = OxmlElement("c:manualLayout")
    for tag, val in (("c:layoutTarget", "inner"), ("c:xMode", "edge"), ("c:yMode", "edge"),
                     ("c:x", x), ("c:y", y), ("c:w", w), ("c:h", h)):
        e = OxmlElement(tag)
        e.set("val", str(val))
        ml.append(e)
    lay.append(ml)
    pa.insert(0, lay)


# ---------------------------------------------------------------- slide frame
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self._theme_fonts()
        self.n = 0
        self.notes_words = {}

    def _theme_fonts(self):
        """Theme heading/body fonts -> Arial Narrow / Arial, so text added later in PowerPoint matches."""
        master = self.prs.slide_master
        for rel in master.part.rels.values():
            if rel.reltype.endswith("/theme"):
                part = rel.target_part
                xml = part.blob.decode("utf-8")
                xml = xml.replace('<a:latin typeface="Calibri Light"', f'<a:latin typeface="{HEAD}"', 1)
                xml = xml.replace('<a:latin typeface="Calibri"', f'<a:latin typeface="{BODY}"', 1)
                part._blob = xml.encode("utf-8")

    def slide(self, title, owner=None, dark=False, footer=True, title_size=30, source=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])   # "Title Only"
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(CHARCOAL if dark else PAPER)
        # lane-line motif: thin dashed vertical line near the left edge
        line(s, 0.42, 0.4, 0.42, 7.1, YELLOW if dark else LANE_LIGHT, width=2.0, dash=True)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(X0), Inches(0.38), Inches(XR - X0), Inches(1.05)
        tf = t.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", Inches(0))
        tf.text = title
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        for r in p.runs:
            r.font.name = HEAD
            r.font.size = Pt(title_size)
            r.font.bold = True
            r.font.color.rgb = rgb(PAPER if dark else CHARCOAL)
        if footer:
            f = "Group 4 · Road Damage Detection"
            if owner:
                f += f" · {OWNERS[owner]}"
            if source:
                f += f" · Source: {source}"
            text(s, X0, 6.9, 10.6, 0.28, f, size=12, color=YELLOW if dark else GREY,
                 anchor=MSO_ANCHOR.MIDDLE, name="Footer")
            text(s, XR - 1.0, 6.9, 1.0, 0.28, str(self.n), size=12, color=YELLOW if dark else GREY,
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, name="Slide number")
        return s

    def notes(self, s, speaker, body):
        txt = f"[{speaker}] {body}"
        s.notes_slide.notes_text_frame.text = txt
        self.notes_words[self.n] = len(body.split())


def card(slide, x, y, w, h, fill=CARD, line_color=CARD_LINE, name=None):
    return box(slide, x, y, w, h, fill=fill, line=line_color, radius=0.08, line_w=0.75, name=name)


def pill(slide, x, y, w, label, fill, color, h=0.3, size=12):
    b = box(slide, x, y, w, h, fill=fill, radius=0.15)
    text(slide, x, y, w, h, label, size=size, bold=True, color=color, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    return b


# ================================================================ slides
def s01_title(dk, d, img):
    s = dk.slide("Road Damage Detection", dark=True, footer=False, title_size=50)
    t = s.shapes.title
    t.top, t.height, t.width = Inches(1.8), Inches(1.75), Inches(6.9)
    t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    text(s, X0, 1.35, 6.8, 0.4, "DATA 255 · GROUP 4 · FINAL PRESENTATION", size=14, bold=True,
         color=YELLOW)
    text(s, X0, 3.8, 6.6, 1.2,
         "A detector we built ourselves to find cracks and potholes in road photos, and a fair "
         "test of which fix solves which problem", size=20, color=PAPER)
    text(s, X0, 5.05, 6.8, 0.8,
         ["Andrea Ng · Caner Akoglu · Tanya Shah", "Uday Patel · Vedant Vilas Vartak"],
         size=16, color=PAPER)
    text(s, X0, 6.0, 6.0, 0.4, "December 2026", size=16, color=YELLOW)
    picture(s, os.path.join(ASSETS, "class_D20.png"), 8.0, 1.55, w=4.83,
            name="Training photo of an alligator crack with its labelled box in yellow")
    text(s, 8.0, 5.25, 4.83, 0.6,
         "Alligator crack (D20): a real training photo, labelled box in yellow", size=12,
         color=LANE_LIGHT)
    dk.notes(s, "Andrea",
             "Good afternoon, we're Group 4. Our project is road damage detection: given an ordinary r"
             "oad photo, our model draws a box around every crack or pothole and names its type. Our r"
             "ule was to build the detector ourselves, with no YOLO and no ready-made detector; only t"
             "he backbone that first reads the image starts from pretrained weights. We'll cover who b"
             "uilt what, how the model works, how we tested three fixes fairly, and what worked. We bu"
             "ilt our own road damage detector and tested, one change at a time, which fix solves whic"
             "h problem.")


def s02_team(dk, d, img):
    s = dk.slide("Five people built one pipeline, from raw photos to these slides", "all")
    stages = [("DATA", "Andrea", "slice, split, samplers"),
              ("MODEL", "Tanya", "backbone, pyramid, head"),
              ("TRAINING", "Uday", "targets, losses, loop"),
              ("EVALUATION", "Uday", "metrics, selection, seeds"),
              ("REPORT & SLIDES", "Caner & Vedant", "analysis, report")]
    bw, gap, y0, bh = 2.2, 0.27, 1.55, 1.6
    for i, (st, who, what) in enumerate(stages):
        x = X0 + i * (bw + gap)
        card(s, x, y0, bw, bh, fill=YELLOW if i < 4 else TINT, line_color=None)
        text(s, x + 0.15, y0 + 0.12, bw - 0.3, bh - 0.2,
             [{"t": st, "size": 13, "bold": True, "color": CHARCOAL},
              {"t": who, "size": 22, "bold": True, "font": HEAD, "space_after": 2},
              {"t": what, "size": 15}], color=CHARCOAL)
        if i < 4:
            line(s, x + bw + 0.03, y0 + bh / 2, x + bw + gap - 0.03, y0 + bh / 2, CHARCOAL,
                 width=1.75, arrow=True)
    contrib = [  # (width, name, rest): exact wording from the team brief
        (3.15, "Andrea", ", data pipeline: repo setup and experiment configs, the 10k slice and "
         "stratified split, the dataset loader, the samplers for empty-road mixing and "
         "repeat-factor sampling."),
        (2.5, "Tanya", ", model architecture: ResNet-34 backbone, feature pyramid with the strip "
         "block, FCOS-style head, detector wrapper, model tests."),
        (3.33, "Uday", ", training and evaluation (lead): target assignment with the nearest-cell "
         "fallback, losses, training loop, metrics and evaluation, checkpoint selection, seed "
         "runs, comparison figures, bug fixes."),
        (2.5, "Caner and Vedant", " (with Uday): results analysis, the IEEE report and its "
         "figures and tables, the published-baseline comparison, and the slides."),
    ]
    cy, ch = 3.4, 2.8
    x = X0
    for w, who, rest in contrib:
        card(s, x, cy, w, ch)
        text(s, x + 0.15, cy + 0.15, w - 0.3, ch - 0.25,
             [{"runs": [(who, {"bold": True}), (rest, {})]}], size=16)
        x += w + 0.2
    text(s, X0, 6.4, XR - X0, 0.45,
         "ResNet = Residual Network · FCOS = Fully Convolutional One-Stage detector · "
         "IEEE = Institute of Electrical and Electronics Engineers (our report format)",
         size=12, color=GREY)
    dk.notes(s, "Uday",
             "Here is how the five of us split the work, following the pipeline left to right. Andrea "
             "built the data side: the configs, our fixed ten-thousand-photo slice and split, the load"
             "er, and the two samplers behind two of our fixes. Tanya built the model: backbone, featu"
             "re pyramid with the strip block, head, and their tests. I led training and evaluation: w"
             "hich grid cell learns which box, the losses, the training loop, metrics, checkpoint sele"
             "ction and seed runs. Caner and Vedant, with me, analysed the results and wrote the repor"
             "t and these slides. Each stage has one owner, and every slide's footer names who to ask.")


def s03_problems(dk, d, img):
    s = dk.slide("Four damage types, and three problems that make them hard to find", "cv",
                 source="our training split (data/manifest.csv)")
    pw, gap, py = 2.86, 0.21, 1.55
    ph = pw * 0.75
    for i, c in enumerate(CLASSES):
        x = X0 + i * (pw + gap)
        picture(s, os.path.join(ASSETS, f"class_{c}.png"), x, py, w=pw,
                name=f"Training photo: {CLASS_NAMES[c]} ({c}) with its labelled box")
        text(s, x, py + ph + 0.06, pw, 0.62,
             [{"runs": [(f"{c} · ", {"bold": True, "color": INK}),
                        (CLASS_NAMES[c], {"bold": True})], "size": 16},
              {"t": CLASS_HINT[c], "size": 13, "color": GREY}])
    cy, chh = 4.4, 2.35
    cards = [(X0, 3.75, "01", "Thin cracks",
              "A crack can be hundreds of pixels long but only 1–2 wide. A small square filter "
              "sees mostly plain road."),
             (X0 + 3.95, 3.75, "02", "Look-alikes",
              "Shadows, manhole covers and lane markings look like cracks and cause false "
              "alarms.")]
    for x, w, num, head, body in cards:
        card(s, x, cy, w, chh)
        text(s, x + 0.2, cy + 0.15, w - 0.4, chh - 0.25,
             [{"t": num, "size": 13, "bold": True, "color": INK},
              {"t": head, "size": 20, "bold": True, "font": HEAD, "space_after": 4},
              {"t": body, "size": 16}])
    x3 = X0 + 7.9
    w3 = XR - x3
    card(s, x3, cy, w3, chh)
    text(s, x3 + 0.2, cy + 0.15, w3 - 0.4, 0.45,
         [{"runs": [("03  ", {"size": 13, "color": INK}),
                    ("Class imbalance", {"size": 20, "font": HEAD})], "bold": True}])
    shares = [round(d["base_share"][c], 1) for c in CLASSES]
    gf = add_chart(s, XL_CHART_TYPE.BAR_CLUSTERED, x3 + 0.1, cy + 0.55, w3 - 0.2, chh - 0.6,
                   CLASSES, [("Share of training boxes", shares)], [CHARCOAL], fmt='0.0"%"',
                   name="Bar chart: share of training boxes per class")
    ch = gf.chart
    ch.plots[0].gap_width = 45
    pt = ch.plots[0].series[0].points[3]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(YELLOW)
    style_axis(ch.category_axis, size=13)
    ch.category_axis.reverse_order = True
    ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
    tick_skip(ch.category_axis)
    style_axis(ch.value_axis, title=f"% of the {d['train_boxes']:,} training boxes", size=12)
    ch.value_axis.maximum_scale = 60
    ch.value_axis.minimum_scale = 0
    ch.value_axis.major_unit = 20
    ch.value_axis.tick_labels.number_format = '0"%"'
    ch.value_axis.tick_labels.number_format_is_linked = False
    dk.notes(s, "Caner",
             "Our data has four damage types: D00, a longitudinal crack along the road; D10, a transve"
             "rse crack across it; D20, alligator cracking, a web like reptile skin; and D40, a pothol"
             "e. Each photo is a real training image with its labelled box in yellow. Three things mak"
             "e these hard. Thin cracks are long but only a pixel or two wide, so a small square filte"
             "r sees mostly road. Look-alikes, like shadows and lane markings, trigger false alarms. A"
             "nd the classes are unbalanced: almost half our training boxes are longitudinal cracks, a"
             "nd only one in eight is a pothole. Each of these three problems gets its own fix.")


def s04_published(dk, d, img):
    s = dk.slide("Published detectors are mostly tuned YOLOs, judged by one overall score", "cv",
                 source="published papers and challenge reports cited in our report")
    labels = [p[0] for p in PUBLISHED]
    kinds = [("single", "Single model"), ("ensemble", "Ensemble"),
             ("winner", "Challenge winner (single model + pseudo-labels)")]
    series = [(name, [p[1] if p[2] == k else None for p in PUBLISHED]) for k, name in kinds]
    gf = add_chart(s, XL_CHART_TYPE.BAR_CLUSTERED, X0, 1.55, 7.75, 4.45, labels, series,
                   [CHARCOAL, "B3AB9B", INK], fmt="0.00", legend=XL_LEGEND_POSITION.TOP,
                   label_pos=XL_LABEL_POSITION.OUTSIDE_END, name="Bar chart: published F1 scores")
    ch = gf.chart
    ch.plots[0].overlap = 100
    ch.plots[0].gap_width = 55
    style_axis(ch.category_axis, size=13)
    ch.category_axis.reverse_order = True
    ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
    style_axis(ch.value_axis, title="F1 score (0 to 1, higher is better)", size=13, gridlines=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 1.0
    ch.value_axis.major_unit = 0.2
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    text(s, X0, 6.05, 7.75, 0.85,
         ["YOLO = You Only Look Once, a family of fast detectors pretrained on everyday photos. "
          "R-CNN = Region-based Convolutional Neural Network. Ensemble = several models whose "
          "boxes are combined. Pseudo-labels = labels that larger models made for extra photos. "
          "Each paper uses its own test set, so this is a rough yardstick."],
         size=12, color=GREY)
    x, w = 8.9, XR - 8.9
    text(s, x, 1.6, w, 0.45, "What none of them shows", size=20, bold=True, font=HEAD)
    items = [("Which change fixes which problem",
              "Each paper reports one overall score, usually from a single training run."),
             ("How often look-alikes cause false alarms",
              "Shadows and manholes are blamed for errors, but no paper we found counts them.")]
    for i, (h1, b1) in enumerate(items):
        yy = 2.2 + i * 2.05
        card(s, x, yy, w, 1.85)
        text(s, x + 0.2, yy + 0.15, w - 0.4, 1.6,
             [{"t": h1, "size": 18, "bold": True, "font": HEAD, "space_after": 4,
               "color": CHARCOAL},
              {"t": b1, "size": 16}])
    text(s, x, 6.3, w, 0.5, "F1: one score from 0 to 1, high only when a detector finds most "
         "damage and draws few wrong boxes.", size=12, color=GREY)
    dk.notes(s, "Caner",
             "Almost every strong published result takes YOLO, short for You Only Look Once, a fast de"
             "tector pretrained on everyday photos, and tunes it. They report F1, which is high only w"
             "hen a model finds the damage and avoids wrong boxes. A single Faster R-CNN scored 0.54; "
             "a modified YOLOv8 reached 0.70. Ensembles of several models reach 0.70 to 0.77. The 2024"
             " winner, a single YOLOv10, reached 0.86 by training on pseudo-labels, labels that larger"
             " models made for extra photos. Test sets differ, so this is a rough yardstick. Published"
             " work reports one score per detector, so you can't tell which change fixed which problem"
             ".")


def s05_data(dk, d, img):
    s = dk.slide("We train on a fixed 10,000-photo slice and score it four ways", "andrea_uday",
                 source="data/manifest.csv, src/eval/metrics.py")
    sp = d["split"]
    lw = 5.65
    text(s, X0, 1.55, lw, 0.45, "Data: RDD2022 (Road Damage Dataset 2022)", size=18, bold=True,
         font=HEAD)
    cats = [f"{n.capitalize()} · {sum(sp[n]):,}" for n in ("train", "val", "test")]
    dmg = [sp[n][0] / sum(sp[n]) * 100 for n in ("train", "val", "test")]
    emp = [sp[n][1] / sum(sp[n]) * 100 for n in ("train", "val", "test")]
    gf = add_chart(s, XL_CHART_TYPE.BAR_STACKED_100, X0, 2.05, lw, 2.75, cats,
                   [("With labelled damage", dmg), ("No labelled damage", emp)],
                   [CHARCOAL, YELLOW], fmt="0", legend=XL_LEGEND_POSITION.TOP,
                   label_pos=XL_LABEL_POSITION.CENTER, name="Stacked bar: photos per split")
    ch = gf.chart
    ch.plots[0].gap_width = 45
    ch.plots[0].overlap = 100
    for si, s_ in enumerate(ch.plots[0].series):
        for pi, n in enumerate(("train", "val", "test")):
            dl = s_.points[pi].data_label
            tf = dl.text_frame
            tf.text = f"{sp[n][si]:,}"
            r = tf.paragraphs[0].runs[0]
            r.font.size = Pt(13)
            r.font.bold = True
            r.font.color.rgb = rgb(PAPER if si == 0 else CHARCOAL)
            dl.position = XL_LABEL_POSITION.CENTER
    style_axis(ch.category_axis, size=13)
    ch.category_axis.reverse_order = True
    ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
    style_axis(ch.value_axis, title="Share of photos in the split (%)", size=12, gridlines=True)
    ch.value_axis.major_unit = 0.25
    ch.value_axis.tick_labels.number_format = "0%"
    ch.value_axis.tick_labels.number_format_is_linked = False
    pct = round(100 * d["n_empty"] / d["n_images"])
    text(s, X0, 4.9, lw, 1.9,
         [{"t": f"{d['n_images']:,} photos from six countries; drone photos left out "
                "(they look straight down)", "bullet": True, "space_after": 5},
          {"t": "Split 80 / 10 / 10 by country with seed 42: the same photos in every run",
           "bullet": True, "space_after": 5},
          {"t": f"About {pct}% ({d['n_empty']:,}) have no labelled damage, so we can count "
                "false alarms", "bullet": True}], size=16)
    x = 6.95
    rw = XR - x
    text(s, x, 1.55, rw, 0.45, "How we score", size=18, bold=True, font=HEAD)
    # IoU picture: real box (green), predicted box (red), overlap shaded
    box(s, x + 0.55, 2.4, 0.95, 0.7, fill=YELLOW)
    box(s, x + 0.05, 2.1, 1.45, 1.0, line=GREEN, line_w=2.5)
    box(s, x + 0.55, 2.4, 1.45, 1.0, line=RED, line_w=2.5, dash=True)
    text(s, x + 0.05, 3.55, 2.2, 0.3, [{"runs": [("real", {"color": GREEN, "bold": True}),
                                               ("  vs  ", {}),
                                               ("predicted", {"color": RED, "bold": True})]}],
         size=12, color=GREY)
    text(s, x + 2.35, 2.05, rw - 2.35, 1.7,
         [{"runs": [("IoU", {"bold": True}), (" (intersection over union) = shaded overlap ÷ "
                                               "area covered by both boxes. Above 0.5, with the "
                                               "right class, counts as a hit.", {})]}], size=16)
    defs = [("F1", " balances precision (share of our boxes that are right) and recall (share "
                   "of real damage we found)."),
            ("AP50", " (average precision at IoU 0.5) asks how well real damage is ranked above "
                     "junk, over all score thresholds."),
            ("mAP", " (mean average precision) repeats AP50 at IoU 0.50 to 0.95, so it also "
                    "rewards tight boxes."),
            ("False alarms per image", f": boxes on the {d['n_test_empty']} test photos with no "
                                       f"labelled damage, ÷ {d['n_test_empty']}. Lower is better.")]
    text(s, x, 3.95, rw, 2.85,
         [{"runs": [(a, {"bold": True, "color": INK}), (b, {})], "space_after": 7}
          for a, b in defs], size=16)
    dk.notes(s, "Andrea",
             "We use RDD2022, the Road Damage Dataset 2022: a fixed slice of 10,000 labelled photos fr"
             "om six countries, without the drone photos that look straight down. It's split 80, 10, 1"
             "0 by country with seed 42, and about 40 percent of photos have no labelled damage, which"
             " lets us count false alarms. IoU, intersection over union, measures how much our box ove"
             "rlaps the real one; above 0.5 with the right class is a hit. F1 is the challenge score, "
             "AP50 measures ranking, and mAP also rewards tight boxes. Every run is scored on the same"
             " 1,001 test photos with the same four numbers.")


def s06_architecture(dk, d, img):
    s = dk.slide("We built the detector ourselves; only the backbone is pretrained", "tanya",
                 source="src/model/ (shapes printed from the model at 640×640)")
    y0, bh = 1.6, 3.65
    cols = [(X0, 1.55), (2.65, 2.45), (5.45, 2.75), (8.55, 2.35), (11.25, XR - 11.25)]
    for (xa, wa), (xb, _) in zip(cols[:-1], cols[1:]):
        line(s, xa + wa + 0.04, y0 + bh / 2, xb - 0.04, y0 + bh / 2, CHARCOAL, width=1.75,
             arrow=True)
    # input
    x, w = cols[0]
    card(s, x, y0, w, bh)
    text(s, x + 0.12, y0 + 0.12, w - 0.2, 0.8,
         [{"t": "INPUT", "size": 12, "bold": True, "color": GREY},
          {"t": "Road photo", "size": 18, "bold": True, "font": HEAD}])
    picture(s, os.path.join(ASSETS, "class_D10.png"), x + 0.12, y0 + 1.0, w=w - 0.24,
            name="Input road photo")
    text(s, x + 0.12, y0 + 2.15, w - 0.2, 1.4,
         [{"t": "3×640×640", "size": 14, "bold": True},
          {"t": "resized and padded to a square", "size": 13, "color": GREY}])
    # backbone (pretrained)
    x, w = cols[1]
    card(s, x, y0, w, bh, fill=PRETRAINED_FILL, line_color=None)
    text(s, x + 0.15, y0 + 0.12, w - 0.25, 0.85,
         [{"t": "BACKBONE · PRETRAINED", "size": 12, "bold": True, "color": GREY},
          {"t": "ResNet-34", "size": 18, "bold": True, "font": HEAD}])
    for i, (nm, shp, frac) in enumerate([("C3", "128×80×80", 1.0), ("C4", "256×40×40", 0.85),
                                         ("C5", "512×20×20", 0.7)]):
        yy = y0 + 1.05 + i * 0.6
        box(s, x + 0.15, yy, (w - 0.3) * frac, 0.48, fill=CARD, radius=0.05)
        text(s, x + 0.25, yy, (w - 0.4), 0.48, [{"runs": [(nm + "  ", {"bold": True}),
                                                          (shp, {})]}], size=14,
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.15, y0 + 2.9, w - 0.3, 0.7, "ImageNet weights; each step halves the size",
         size=13, color=CHARCOAL)
    # neck (ours)
    x, w = cols[2]
    card(s, x, y0, w, bh, fill=YELLOW, line_color=None)
    text(s, x + 0.15, y0 + 0.12, w - 0.25, 0.85,
         [{"t": "NECK · OURS", "size": 12, "bold": True, "color": CHARCOAL},
          {"t": "FPN + strip block", "size": 18, "bold": True, "font": HEAD}])
    for i, (nm, shp) in enumerate([("P3", "128×80×80"), ("P4", "128×40×40"), ("P5", "128×20×20"),
                                   ("P6", "128×10×10"), ("P7", "128×5×5")]):
        yy = y0 + 1.0 + i * 0.4
        box(s, x + 0.15, yy, (w - 0.3) * (1 - i * 0.1), 0.34, fill=CARD, radius=0.05)
        text(s, x + 0.25, yy, w - 0.4, 0.34, [{"runs": [(nm + "  ", {"bold": True}), (shp, {})]}],
             size=13, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.15, y0 + 3.05, w - 0.3, 0.55, "strip block on every level in Runs 2 and 5",
         size=13)
    # head (ours)
    x, w = cols[3]
    card(s, x, y0, w, bh, fill=YELLOW, line_color=None)
    text(s, x + 0.15, y0 + 0.12, w - 0.25, 0.85,
         [{"t": "HEAD · OURS", "size": 12, "bold": True, "color": CHARCOAL},
          {"t": "FCOS-style head", "size": 18, "bold": True, "font": HEAD}])
    for i, lab in enumerate(["4 class scores", "4 box distances", "1 centerness"]):
        yy = y0 + 1.05 + i * 0.55
        box(s, x + 0.15, yy, w - 0.3, 0.45, fill=CARD, radius=0.05)
        text(s, x + 0.25, yy, w - 0.4, 0.45, lab, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.15, y0 + 2.75, w - 0.3, 0.85,
         f"for every cell of every level: {EXTRA_FACTS['cells_per_image']:,} cells per photo",
         size=13)
    # output
    x, w = cols[4]
    card(s, x, y0, w, bh)
    text(s, x + 0.12, y0 + 0.12, w - 0.2, bh - 0.2,
         [{"t": "OUTPUT", "size": 12, "bold": True, "color": GREY},
          {"t": "Boxes", "size": 18, "bold": True, "font": HEAD, "space_after": 6},
          {"t": "class + score", "size": 14, "bold": True, "space_after": 6},
          {"t": "keep score ≥ threshold; NMS drops duplicates; at most 100 per photo",
           "size": 13, "color": GREY}])
    # legend + definitions
    yl = 5.45
    box(s, X0, yl + 0.05, 0.3, 0.22, fill=YELLOW)
    text(s, X0 + 0.4, yl, 4.0, 0.32, "written and trained from scratch by us", size=13,
         anchor=MSO_ANCHOR.MIDDLE)
    box(s, 5.3, yl + 0.05, 0.3, 0.22, fill=PRETRAINED_FILL)
    text(s, 5.7, yl, 4.5, 0.32, "pretrained on ImageNet (approved)", size=13,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, X0, 5.9, XR - X0, 0.95,
         ["Shapes are channels × height × width. FPN = Feature Pyramid Network: mixes coarse "
          "and fine maps into 5 levels. FCOS = Fully Convolutional One-Stage: every cell predicts "
          "a box directly, with no preset anchor boxes. NMS = non-maximum suppression: of "
          "overlapping boxes, keep the highest-scoring one."], size=13, color=GREY)
    dk.notes(s, "Tanya",
             "Here is the detector, left to right, with tensor shapes for one 640-by-640 photo. Grey i"
             "s the only pretrained part: a ResNet-34 backbone with ImageNet weights, which turns the "
             "photo into three feature maps, each smaller but richer. Everything yellow we wrote and t"
             "rained ourselves. The neck, a feature pyramid network, mixes coarse and fine maps into f"
             "ive levels, P3 to P7, and holds our strip block in Runs 2 and 5. The head gives every ce"
             "ll class scores, four box distances and a centerness score. Non-maximum suppression then"
             " keeps the best of overlapping boxes. Everything after the backbone is ours.")


def s07_levels(dk, d, img):
    s = dk.slide("The model sees five zoom levels, and every cell makes a prediction", "tanya",
                 source="src/model/neck.py, head.py, detector.py")
    pw, gap, py = 2.25, 0.2, 1.55
    ph = pw * 0.75
    info = [("P3", 8, 80, "small damage"), ("P4", 16, 40, ""), ("P5", 32, 20, ""),
            ("P6", 64, 10, ""), ("P7", 128, 5, "large damage")]
    for i, (lvl, st, n, hint) in enumerate(info):
        x = X0 + i * (pw + gap)
        picture(s, img["grid_" + lvl], x, py, w=pw, name=f"Grid of level {lvl}, stride {st}")
        paras = [{"runs": [(lvl, {"bold": True, "color": INK}),
                           (f" · cell every {st} px", {"bold": True})], "size": 15},
                 {"t": f"{n}×{n} cells" + (f" · {hint}" if hint else ""), "size": 13,
                  "color": GREY}]
        text(s, x, py + ph + 0.05, pw, 0.6, paras)
    text(s, X0, 3.95, XR - X0, 0.3,
         "Grids drawn to scale on a training photo 640 px wide. Stride = input pixels per cell.",
         size=12, color=GREY)
    # one cell, one box
    bx, by, bw_, bh_ = 1.25, 4.62, 3.7, 1.8
    card(s, X0, 4.4, 5.55, 2.4)
    box(s, bx, by, bw_, bh_, line=GREEN, line_w=2.5)
    cx, cy = bx + 1.25, by + 0.8
    box(s, cx - 0.2, cy - 0.2, 0.4, 0.4, line=INK, line_w=1.25, dash=True)
    oval(s, cx - 0.08, cy - 0.08, 0.16, YELLOW)
    line(s, cx - 0.1, cy, bx + 0.02, cy, CHARCOAL, 1.5, arrow=True)
    line(s, cx + 0.1, cy, bx + bw_ - 0.02, cy, CHARCOAL, 1.5, arrow=True)
    line(s, cx, cy - 0.1, cx, by + 0.02, CHARCOAL, 1.5, arrow=True)
    line(s, cx, cy + 0.1, cx, by + bh_ - 0.02, CHARCOAL, 1.5, arrow=True)
    for lab, lx, ly in (("l", bx + 0.45, cy - 0.33), ("r", cx + 1.1, cy - 0.33),
                        ("t", cx + 0.07, by + 0.05), ("b", cx + 0.07, cy + 0.45)):
        text(s, lx, ly, 0.3, 0.3, lab, size=16, bold=True, color=INK)
    text(s, bx, by + bh_ + 0.02, 4.5, 0.3,
         [{"runs": [("green", {"color": GREEN, "bold": True}),
                    (" = real box · ", {}), ("yellow dot", {"color": INK, "bold": True}),
                    (" = one cell's centre", {})]}], size=12, color=GREY)
    x = 6.7
    rows = [("4 class scores", "one per damage type, 0 to 1: how likely that damage is centred "
                               "here"),
            ("4 distances: l, t, r, b", "pixels from the cell centre to the left, top, right "
                                        "and bottom box edges"),
            ("1 centerness", "near 1 at the middle of a box, near 0 at its edge. Final score = "
                             "√(class score × centerness), so edge cells rank lower")]
    for i, (h1, b1) in enumerate(rows):
        yy = 4.4 + i * 0.82
        box(s, x, yy + 0.06, 0.12, 0.62, fill=YELLOW)
        text(s, x + 0.3, yy, XR - x - 0.3, 0.8,
             [{"t": h1, "size": 16, "bold": True}, {"t": b1, "size": 14, "color": CHARCOAL}])
    dk.notes(s, "Tanya",
             "The five pyramid levels are the same photo at five zoom levels, drawn to scale. P3 has a"
             " cell every 8 pixels, the stride, giving 80 by 80 cells for small, thin damage. P7 has a"
             " cell every 128 pixels, only 5 by 5, for large damage. Every cell predicts three things:"
             " four class scores, one per damage type; four distances from its centre to the box's lef"
             "t, top, right and bottom edges; and centerness, high near the middle of a box, which ran"
             "ks edge cells lower. Every cell at every zoom level predicts a class, a box, and how cen"
             "tral it is.")


def s08_assign(dk, d, img):
    fb = EXTRA_FACTS["fallback"]
    s = dk.slide("Training decides which cell is responsible for which box", "uday",
                 source="src/loss/targets.py, losses.py; NOTES.md (train-split check)")
    text(s, X0, 1.5, XR - X0, 0.6,
         "A cell learns a box if its centre is inside the box and the box size suits the cell's "
         "level. If two boxes compete for a cell, the smaller box gets it.", size=16)
    ph, pw = 2.35, 2.35 * 240 / 460
    pos = EXTRA_FACTS["three_boxes_pos"]
    for i, lvl in enumerate(["P3", "P4", "P5"]):
        x = X0 + i * (pw + 0.2)
        picture(s, img["assign_" + lvl], x, 2.2, h=ph,
                name=f"Positive cells on {lvl} for three hand-made boxes")
        text(s, x - 0.05, 2.2 + ph + 0.05, pw + 0.15, 0.55,
             [{"t": lvl, "size": 14, "bold": True},
              {"t": f"{pos[lvl]} cells", "size": 13, "color": GREY}], align=PP_ALIGN.CENTER)
    xt = X0 + 3 * (pw + 0.2) + 0.15
    rows = [["Level", "Stride", "Box size (px)"], ["P3", "8", "0–64"], ["P4", "16", "64–128"],
            ["P5", "32", "128–256"], ["P6", "64", "256–512"], ["P7", "128", "512 and up"]]
    table(s, xt, 2.2, 3.4, [0.8, 0.95, 1.65], rows, size=14, row_h=0.39,
          name="Table: size range per level")
    text(s, xt, 4.6, 3.4, 0.55, "Box size = largest distance from a cell to the box edges",
         size=12, color=GREY)
    xc = xt + 3.65
    wc = XR - xc
    card(s, xc, 2.2, wc, 2.95)
    text(s, xc + 0.2, 2.3, wc - 0.35, 2.8,
         [{"t": "BOXES WITH NO CELL TO LEARN FROM", "size": 12, "bold": True, "color": INK},
          {"t": f"{fb['before_pct']}% → {fb['after_pct']}%", "size": 36, "bold": True,
           "font": HEAD},
          {"t": f"{fb['before_n']} → {fb['after_n']} of {fb['boxes']:,} training boxes, mostly "
                "thin cracks between cell centres", "size": 14, "space_after": 6},
          {"t": "Our nearest-cell fallback gives each such box its nearest P3 cell.", "size": 14,
           "bold": True}])
    ly, lh = 5.35, 1.45
    lw = (XR - X0 - 0.4) / 3
    losses = [("Focal loss: which class?",
               "Focuses on hard cells; the many easy road cells count very little."),
              ("GIoU loss: where is the box?",
               "GIoU = generalized intersection over union: rewards overlap with the real box."),
              ("Centerness loss: how central?",
               "Teaches each cell how close it is to the middle of its box.")]
    for i, (h1, b1) in enumerate(losses):
        x = X0 + i * (lw + 0.2)
        card(s, x, ly, lw, lh, fill=TINT, line_color=None)
        text(s, x + 0.18, ly + 0.1, lw - 0.3, lh - 0.15,
             [{"t": h1, "size": 17, "bold": True, "font": HEAD, "space_after": 3},
              {"t": b1, "size": 14}])
    dk.notes(s, "Uday",
             "Training first decides which cells are responsible for each real box: cells whose centre"
             " is inside the box, on the level that matches the box size. In the picture, the small bo"
             "x gets 35 cells on P3. We found a gap: 2.3 percent of training boxes, mostly thin cracks"
             ", got no cell, so the model was taught 'no damage here'. Our fallback gives each one its"
             " nearest fine cell, cutting that to 0.1 percent. Three losses then train the cells: foca"
             "l for the class, GIoU for box overlap, and centerness. With our fallback, almost every r"
             "eal box has a cell that learns from it.")


def s09_differ(dk, d, img):
    s = dk.slide("We differ from YOLO by design, and from our baseline by one change", "tanya_cv",
                 source="src/, configs/*.yaml; published papers")
    wa = 7.35
    text(s, X0, 1.55, wa, 0.45, "(a) Published YOLO-style detectors vs ours", size=18, bold=True,
         font=HEAD)
    rows = [["", "Published YOLO-style", "Ours"],
            ["Training signal", "Built-in YOLO label assigner",
             "Our FCOS assignment + nearest-cell fallback"],
            ["Pretraining", "Whole detector pretrained on COCO",
             "Only the backbone, on ImageNet"],
            ["Neck and head", "Ready-made from the YOLO family", "Written and trained by us"],
            ["Scoring", "One overall score", "One metric per problem"]]
    fills = {(i, 2): "FBEFC4" for i in range(1, 5)}
    table(s, X0, 2.05, wa, [1.55, 2.9, 2.9], rows, size=15, row_h=0.78, fills=fills,
          bolds={(i, 0): True for i in range(1, 5)},
          aligns={0: PP_ALIGN.LEFT, 1: PP_ALIGN.LEFT, 2: PP_ALIGN.LEFT},
          name="Table: published detectors vs ours")
    text(s, X0, 6.05, wa, 0.75,
         "COCO = Common Objects in Context, a large dataset of everyday-object photos. Label "
         "assigner = the rule that decides which predictions learn from which real box.",
         size=12, color=GREY)
    xb = X0 + wa + 0.35
    wb = XR - xb
    text(s, xb, 1.55, wb, 0.45, "(b) Our Run 1 baseline vs Runs 2–5", size=18, bold=True,
         font=HEAD)
    rows = [["Run", "What it adds"],
            ["1", "Baseline: ResNet-34 + FPN + FCOS-style head, focal loss"],
            ["2", "+ strip block (thin cracks)"],
            ["3", "+ 25% empty-road photos (look-alikes)"],
            ["4", "+ repeat-factor sampling (rare classes)"],
            ["5", "All three fixes"]]
    table(s, xb, 2.05, wb, [0.7, wb - 0.7], rows, size=15, row_h=0.65,
          aligns={0: PP_ALIGN.CENTER, 1: PP_ALIGN.LEFT},
          bolds={(i, 0): True for i in range(1, 6)}, name="Table: what each run adds")
    text(s, xb, 6.05, wb, 0.75, "Everything else is identical, so each difference traces to "
         "one fix.", size=12, color=GREY)
    dk.notes(s, "Tanya",
             "There are two baselines. Published YOLO-style detectors decide which predictions learn f"
             "rom which box with a built-in label assigner; we wrote our own FCOS assignment with the "
             "nearest-cell fallback. Their whole detector is pretrained on COCO, a large everyday-obje"
             "ct dataset; only our backbone is pretrained. Their neck and head are ready-made; ours ar"
             "e written by us. And they report one score, while we measure each problem. Our second ba"
             "seline is our own Run 1: Runs 2, 3 and 4 each add exactly one fix, and Run 5 adds all th"
             "ree. We differ from YOLO by design, and from our own baseline by exactly one change per "
             "run.")


def s10_fixes(dk, d, img):
    s = dk.slide("Each problem gets one targeted fix, tested in its own run", "tanya_andrea",
                 source="src/model/neck.py, src/data/samplers.py, configs/*.yaml")
    cw, gap, y0, chh = 3.86, 0.25, 1.55, 5.25
    cfg = d["cfg"]
    k = cfg["model"]["strip_k"]
    bs = cfg["train"]["batch_size"]
    n_empty = round(0.25 * bs)
    specs = [
        ("Thin cracks", f"Strip block (Run 2)",
         f"Adds long 1×{k} and {k}×1 filters on every pyramid level, shaped like cracks.",
         "What we expected: higher crack AP50 (D00, D10)"),
        ("Look-alikes", "Empty-road mixing (Run 3)",
         f"{n_empty} of every {bs} training photos have no labelled damage, so the model practises "
         "'nothing here'.",
         "What we expected: fewer false alarms per image"),
        ("Rare classes", "Repeat-factor sampling (Run 4)",
         "Photos with rare classes are shown more often: the rarer, the more repeats.",
         "What we expected: higher rare-class AP50 (D40)"),
    ]
    for i, (prob, fix, how, check) in enumerate(specs):
        x = X0 + i * (cw + gap)
        card(s, x, y0, cw, chh)
        pill(s, x + 0.2, y0 + 0.2, 2.6, f"PROBLEM · {prob.upper()}", TINT, INK)
        ax, ay = x + 0.2, y0 + 0.7          # drawing area: (cw-0.4) x 1.7
        if i == 0:
            c = 0.15
            line(s, ax + 0.05, ay + 1.45, ax + cw - 0.45, ay + 0.35, CHARCOAL, 2.0)  # a crack
            for r_ in range(3):
                for q in range(3):
                    box(s, ax + 0.15 + q * c, ay + 0.55 + r_ * c, c, c, line=INK, line_w=1.0)
            for q in range(k):
                box(s, ax + 0.85 + q * c, ay + 0.95, c, c, fill=YELLOW, line=CHARCOAL, line_w=0.5)
            cv = 0.13
            for r_ in range(k):
                box(s, ax + 2.85, ay + 0.15 + r_ * cv, c, cv, fill=YELLOW, line=CHARCOAL,
                    line_w=0.5)
            text(s, ax + 0.1, ay + 0.15, 0.7, 0.3, "3×3", size=12, bold=True, color=INK)
            text(s, ax + 0.85, ay + 1.15, 1.2, 0.3, f"1×{k}", size=12, bold=True)
            text(s, ax + 3.05, ay + 0.6, 0.5, 0.3, f"{k}×1", size=12, bold=True)
        elif i == 1:
            sq, g = 0.32, 0.07
            for j in range(bs):
                r_, q = divmod(j, 4)
                empty = j >= bs - n_empty
                box(s, ax + 0.1 + q * (sq + g), ay + 0.05 + r_ * (sq + g), sq, sq,
                    fill=YELLOW if empty else "5A5F66", line=None, radius=0.04)
            text(s, ax + 1.85, ay + 0.15, cw - 2.3, 1.4,
                 [{"runs": [("■ ", {"color": "5A5F66"}), (f"{bs - n_empty} with damage", {})]},
                  {"runs": [("■ ", {"color": YELLOW}), (f"{n_empty} empty roads", {})]},
                  {"t": f"= one batch of {bs}", "color": GREY}], size=13)
        else:
            rc = d["r_c"]
            for j, c_ in enumerate(CLASSES):
                yy = ay + 0.1 + j * 0.38
                text(s, ax, yy, 0.55, 0.3, c_, size=13, bold=True, anchor=MSO_ANCHOR.MIDDLE)
                bwid = rc[c_] * 1.35
                box(s, ax + 0.6, yy + 0.04, bwid, 0.24, fill=YELLOW if c_ == "D40" else "5A5F66")
                text(s, ax + 0.65 + bwid, yy, 0.6, 0.3, f"{rc[c_]:.2f}×", size=13,
                     anchor=MSO_ANCHOR.MIDDLE)
            text(s, ax, ay + 1.62, cw - 0.4, 0.3, "repeat factor per class", size=12, color=GREY)
        text(s, x + 0.2, y0 + 2.75, cw - 0.4, 2.4,
             [{"t": fix, "size": 20, "bold": True, "font": HEAD, "space_after": 4},
              {"t": how, "size": 16, "space_after": 8},
              {"t": check, "size": 16, "bold": True, "color": INK}])
    dk.notes(s, "Andrea",
             "Here are the three fixes. For thin cracks, the strip block adds long one-by-eleven and e"
             "leven-by-one filters on every pyramid level, so a cell can look along a crack instead of"
             " at a small square. For look-alikes, empty-road mixing puts four photos with no labelled"
             " damage into every batch of sixteen, so the model practises saying 'nothing here'. For r"
             "are classes, repeat-factor sampling shows photos with rare damage more often: pothole ph"
             "otos about 1.7 times as often. Each fix has an expected effect we can measure. One probl"
             "em, one fix, and one number that tells us whether it worked.")


def s11_fair(dk, d, img):
    cfg = d["cfg"]
    sp = d["split"]
    s = dk.slide("A fair test: same data, seed and steps; only one setting changes", "uday",
                 source="configs/*.yaml, select_checkpoints.py, runs/seed_spread.json")
    chips = [f"Same {sum(sp['train']):,} training photos", f"Same seed: {cfg['seed']}",
             f"{cfg['train']['total_steps']:,} steps of {cfg['train']['batch_size']} photos",
             f"Same {sum(sp['test']):,} test photos"]
    cw = (XR - X0 - 3 * 0.2) / 4
    for i, c in enumerate(chips):
        x = X0 + i * (cw + 0.2)
        card(s, x, 1.6, cw, 0.7, fill=TINT, line_color=None)
        text(s, x, 1.6, cw, 0.7, c, size=16, bold=True, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    flow = [("Train", "save checkpoints at steps 3,000, 6,000 and 9,000"),
            ("Validation split", "pick the checkpoint and score threshold with the best F1"),
            ("Freeze", f"threshold fixed (Run 1: {run(d, 1)['score_threshold']:.2f})"),
            ("Test split", "scored once, with nothing left to tune")]
    fw = (XR - X0 - 3 * 0.4) / 4
    for i, (h1, b1) in enumerate(flow):
        x = X0 + i * (fw + 0.4)
        card(s, x, 2.6, fw, 1.4, fill=YELLOW if i == 3 else CARD,
             line_color=None if i == 3 else CARD_LINE)
        text(s, x + 0.15, 2.68, fw - 0.3, 1.3,
             [{"t": h1, "size": 18, "bold": True, "font": HEAD}, {"t": b1, "size": 15}])
        if i < 3:
            line(s, x + fw + 0.05, 3.3, x + fw + 0.35, 3.3, CHARCOAL, 1.75, arrow=True)
    text(s, X0, 4.3, 7.0, 0.45, "Noise check: the baseline trained with 3 seeds", size=18,
         bold=True, font=HEAD)
    f1, fa = d["seed"]["F1@0.5"], d["seed"]["False alarms / image"]
    rows = [["Metric (test)", "Seed 42", "Seed 43", "Seed 44", "Range"],
            ["F1"] + [f3(v) for v in f1["values"]] + [rng(f1)],
            ["False alarms / image"] + [f3(v) for v in fa["values"]] + [rng(fa)]]
    table(s, X0, 4.8, 7.0, [2.2, 1.05, 1.05, 1.05, 1.65], rows, size=15, row_h=0.5,
          bolds={(1, 4): True, (2, 4): True}, name="Table: baseline seed noise")
    xr = 8.2
    card(s, xr, 4.3, XR - xr, 2.5, fill=CHARCOAL, line_color=None)
    text(s, xr + 0.25, 4.45, XR - xr - 0.45, 2.25,
         [{"t": "Our rule", "size": 13, "bold": True, "color": YELLOW},
          {"t": "A change counts as real only if it is clearly outside the seed range.",
           "size": 18, "bold": True, "font": HEAD, "color": PAPER, "space_after": 6},
          {"t": "Three seeds give a rough estimate, so we compare against the full range.",
           "size": 14, "color": PAPER}])
    dk.notes(s, "Uday",
             "Every run uses the same training photos, seed 42, and exactly 9,000 steps of 16 photos. "
             "We count steps, not epochs, because the samplers change how long an epoch is. Every choi"
             "ce is made on the validation split: we pick the checkpoint and score threshold with the "
             "best validation F1 and freeze them. Only then do we score the test split, once. Because "
             "one run can be lucky, we trained the baseline with two more seeds: test F1 ranged from 0"
             ".436 to 0.447, false alarms from 0.254 to 0.302 per image. A difference counts as real o"
             "nly if it is clearly bigger than this seed range.")


def s12_headline(dk, d, img):
    s = dk.slide("Empty-road mixing halves false alarms per image", "results",
                 source="runs/summary.json, runs/seed_spread.json")
    names = ["Run 1 Baseline", "Run 2 + Strip", "Run 3 + Empty roads", "Run 4 + Rare sampling",
             "Run 5 All three"]
    fa = [r["false_alarms_per_image"] for r in d["runs"]]
    with_e = [v if i in (2, 4) else None for i, v in enumerate(fa)]
    without = [v if i not in (2, 4) else None for i, v in enumerate(fa)]
    cx, cy, cw, chh = X0, 1.55, 8.0, 4.55
    gf = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, cx, cy, cw, chh, names,
                   [("Trained without empty roads", without),
                    ("Trained with 25% empty roads", with_e)], ["8D877B", YELLOW],
                   legend=XL_LEGEND_POSITION.TOP, label_pos=XL_LABEL_POSITION.OUTSIDE_END,
                   label_size=14, name="Column chart: false alarms per image by run")
    ch = gf.chart
    ch.plots[0].overlap = 100
    ch.plots[0].gap_width = 60
    vmax = 0.4
    style_axis(ch.category_axis, size=13)
    style_axis(ch.value_axis, title="False alarms per image (boxes ÷ 398 photos)", size=13,
               gridlines=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = vmax
    ch.value_axis.major_unit = 0.1
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    px, py, pw, ph = 0.11, 0.13, 0.74, 0.68
    manual_plot_layout(ch, px, py, pw, ph)
    sr = d["seed"]["False alarms / image"]
    top = cy + chh * (py + ph * (1 - sr["max"] / vmax))
    bot = cy + chh * (py + ph * (1 - sr["min"] / vmax))
    left = cx + cw * px
    right = cx + cw * (px + pw)
    box(s, left, top, right - left, bot - top, fill="6A6F75", alpha=22,
        name="Baseline seed range band")
    line(s, left, top, right + 0.08, top, GREY, 1.0, dash=True)
    line(s, left, bot, right + 0.08, bot, GREY, 1.0, dash=True)
    text(s, right + 0.12, top - 0.12, cx + cw - right - 0.1, 0.8,
         [{"t": "Baseline seed range", "size": 12, "bold": True},
          {"t": rng(sr), "size": 12}], color=GREY)
    e = EXTRA_FACTS["empty_overlap"]
    text(s, X0, 6.2, cw, 0.6,
         [{"runs": [(f"On the {d['n_test_empty']} test photos with no labelled damage, ", {}),
                    (f"Run 1 alone put a box on {e['run1_only']}; Run 3 alone on "
                     f"{e['run3_only']}.", {"bold": True})]}], size=16)
    x = 9.15
    w = XR - x
    text(s, x, 1.6, w, 0.7, f"The {d['n_test_empty']} test photos with no labelled damage",
         size=16, bold=True)
    tiles = [("Run 1 only", e["run1_only"], CHARCOAL, PAPER),
             ("Run 3 only", e["run3_only"], YELLOW, CHARCOAL),
             ("Both runs", e["both"], TINT, CHARCOAL),
             ("Neither run", e["neither"], CARD, CHARCOAL)]
    tw, th = (w - 0.2) / 2, 1.45
    for i, (lab, n, fill, col) in enumerate(tiles):
        tx = x + (i % 2) * (tw + 0.2)
        ty = 2.35 + (i // 2) * (th + 0.2)
        card(s, tx, ty, tw, th, fill=fill, line_color=CARD_LINE if fill == CARD else None)
        text(s, tx + 0.15, ty + 0.1, tw - 0.25, th - 0.15,
             [{"t": str(n), "size": 36, "bold": True, "font": HEAD, "color": col},
              {"t": lab, "size": 14, "color": col}])
    text(s, x, 5.65, w, 1.2,
         "photos that got at least one box above the run's frozen threshold", size=13,
         color=GREY)
    dk.notes(s, "Caner",
             "This is our headline: false alarms per image, boxes on photos with no labelled damage. T"
             "he grey band is the baseline's range across three seeds. Runs 1, 2 and 4, trained withou"
             "t empty roads, sit in or above the band. Runs 3 and 5, trained with empty roads, drop to"
             " 0.131 and 0.123: less than half, and far below the lowest seed. Photo by photo, the bas"
             "eline alone boxed 67 of the 398 no-damage photos, Run 3 alone only 11, so Run 3 removes "
             "false alarms rather than moving them. Training on empty roads halves false alarms, and t"
             "he drop is far bigger than seed noise.")


def s13_real_noise(dk, d, img):
    s = dk.slide("Beyond seed noise: fewer false alarms, and worse transverse cracks", "results",
                 source="runs/summary.json, runs/seed_spread.json")
    sd = d["seed"]
    keys = [("F1", "test_f1", "F1@0.5"), ("AP50", "test_AP50", "AP50"),
            ("D00 AP50", ("D00",), "D00 AP50"),
            ("D10 AP50", ("D10",), "D10 AP50"),
            ("D40 AP50", ("D40",), "D40 AP50"),
            ("FA / image", "false_alarms_per_image", "False alarms / image")]

    def val(r, k):
        return r["test_per_class_AP50"][k[0]] if isinstance(k, tuple) else r[k]

    rows = [["Run"] + [k[0] for k in keys], ["Seed range"] + [rng(sd[k[2]]) for k in keys]]
    short = ["1 Baseline", "2 Strip", "3 Empty roads", "4 Rare sampling", "5 All three"]
    for i, r in enumerate(d["runs"]):
        rows.append([short[i]] + [f3(val(r, k[1])) for k in keys])
    fills = {(1, j): TINT for j in range(7)}
    colors, bolds = {}, {(1, j): True for j in range(7)}
    REAL, SUGG, NEG = YELLOW, "FBEFC4", CHARCOAL
    # columns: 1 F1, 2 AP50, 3 D00, 4 D10, 5 D40, 6 FA; rows: 2 = Run 1 ... 6 = Run 5
    for (rr, cc, f) in [(4, 6, REAL), (6, 6, REAL), (4, 2, SUGG), (4, 3, SUGG), (5, 4, NEG)]:
        fills[(rr, cc)] = f
        bolds[(rr, cc)] = True
        if f == NEG:
            colors[(rr, cc)] = PAPER
    tw = 7.95
    table(s, X0, 1.55, tw, [1.65] + [1.05] * 6, rows, size=14, row_h=0.46,
          fills=fills, colors=colors, bolds=bolds, name="Table: results vs seed range")
    text(s, X0, 5.0, tw, 0.3, "D00 longitudinal · D10 transverse · D40 pothole · FA = false "
         "alarms · seed range: baseline, seeds 42–44", size=12, color=GREY)
    run3, run4 = run(d, 3), run(d, 4)
    fa = sd["False alarms / image"]
    verdicts = [
        ("REAL", YELLOW, CHARCOAL, f"False alarms: Runs 3 and 5 at "
         f"{f3(run3['false_alarms_per_image'])} and {f3(run(d, 5)['false_alarms_per_image'])}, "
         f"vs {rng(fa)}"),
        ("SUGGESTIVE", "FBEFC4", CHARCOAL, f"Run 3's AP50 {f3(run3['test_AP50'])} and D00 AP50 "
         f"{f3(run3['test_per_class_AP50']['D00'])}: about one seed range above the best seed"),
        ("NOISE", TINT, GREY, "Strip block (Run 2): inside or just above the range everywhere"),
        ("REAL, NEGATIVE", CHARCOAL, PAPER, f"Run 4's D10 AP50 {f3(run4['test_per_class_AP50']['D10'])}"
         f" vs {rng(sd['D10 AP50'])}"),
        ("NOISE", TINT, GREY, f"Run 4's D40 AP50 {f3(run4['test_per_class_AP50']['D40'])} vs "
         f"{rng(sd['D40 AP50'])}, our noisiest metric"),
    ]
    x = X0 + tw + 0.3
    w = XR - x
    for i, (tag, fill, col, body) in enumerate(verdicts):
        yy = 1.55 + i * 0.98
        pill(s, x, yy, 1.75, tag, fill, col, h=0.3)
        text(s, x, yy + 0.34, w, 0.62, body, size=14)
    b, r = EXTRA_FACTS["rfs_class_share"], d["base_share"]
    card(s, X0, 5.4, tw, 1.4, fill=TINT, line_color=None)
    text(s, X0 + 0.2, 5.47, tw - 0.35, 1.3,
         [{"t": "Did rare sampling starve transverse cracks?", "size": 16, "bold": True},
          {"t": f"No: their share of training boxes stayed about 20% ({r['D10']:.1f}% → "
                f"{b['D10']:.1f}%). The cause of the D10 drop is still open.", "size": 16}])
    dk.notes(s, "Vedant",
             "The top row is the baseline's seed range. The false-alarm drop is real. Run 3's AP50 and"
             " longitudinal-crack AP50 sit about one seed range above the best seed: suggestive, not p"
             "roven. The strip block stays inside or just above the range, so we call it noise. Rare s"
             "ampling hurt transverse cracks, 0.236 against a very tight range: a real negative. Its p"
             "othole gain is inside our noisiest metric. Did it starve transverse cracks of examples? "
             "No, their share stayed about 20 percent, so the cause is open. Only the false-alarm drop"
             " and the transverse-crack loss are clearly outside seed noise.")


def s14_examples(dk, d, img):
    s = dk.slide("Run 3 skips roads with no labelled damage and still finds real cracks",
                 "uday", source="runs/figures/compare_2–4.png (test split)")
    t1, t3 = run(d, 1)["score_threshold"], run(d, 3)["score_threshold"]
    cw = (XR - X0 - 0.4) / 3
    ph = cw / 2                                   # panels are cropped at 2:1
    cols = [("compare_2", "Norway · no labelled damage", "Run 1: one D00 box, score 0.74. "
             "Run 3: none."),
            ("compare_3", "Japan · no labelled damage", "Run 1: one D00 box, score 0.72. "
             "Run 3: none."),
            ("compare_4", "United States · 3 labelled cracks", "Both runs find all 3 (2 D00, "
             "1 D10), no extra box.")]
    for i, (key, head, cap) in enumerate(cols):
        x = X0 + i * (cw + 0.2)
        text(s, x, 1.5, cw, 0.35, head, size=15, bold=True)
        for j, (tag, suffix) in enumerate((("Run 1 · baseline", "run1"),
                                           ("Run 3 · + empty roads", "run3"))):
            yy = 1.9 + j * (ph + 0.08)
            picture(s, img[f"{key}_{suffix}"], x, yy, w=cw, name=f"{head}: {tag}")
            box(s, x, yy, 2.05, 0.3, fill=CHARCOAL)
            text(s, x + 0.08, yy, 2.0, 0.3, tag, size=12, bold=True, color=PAPER,
                 anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, 1.9 + 2 * ph + 0.12, cw, 0.4, cap, size=13)
    text(s, X0, 6.42, XR - X0, 0.42,
         [{"runs": [("Green", {"bold": True, "color": GREEN}), (" = labelled damage.   ", {}),
                    ("Red", {"bold": True, "color": RED}),
                    (f" = prediction above the run's frozen threshold (Run 1: {t1:.2f}, Run 3: "
                     f"{t3:.2f}), with class and score. Photos picked by fixed rules over the "
                     "whole test split.", {})]}], size=13)
    dk.notes(s, "Vedant",
             "Green boxes are labelled damage; red boxes are predictions above each run's frozen thres"
             "hold. The first two test photos have no labelled damage. On a Norwegian road the baselin"
             "e boxes the road edge as a longitudinal crack, score 0.74; Run 3 draws nothing. On a Jap"
             "anese street, the same: 0.72, and nothing from Run 3. We say 'no labelled damage' becaus"
             "e a faint crack could be unlabelled. The third photo has three real cracks, and both run"
             "s find all three with the right class. Run 3 drops boxes on roads with no labelled damag"
             "e without losing the real cracks in this example.")


def s15_conclusion(dk, d, img):
    s = dk.slide("We score below published detectors, and we know why", "cv",
                 source="runs/summary.json; published papers")
    best = max(d["runs"], key=lambda r: r["test_f1"])
    lo = min(p[1] for p in PUBLISHED if p[2] == "single")
    hi = max(p[1] for p in PUBLISHED if p[2] == "single")
    w1 = 3.75
    card(s, X0, 1.55, w1, 5.25, fill=CHARCOAL, line_color=None)
    text(s, X0 + 0.25, 1.75, w1 - 0.4, 4.9,
         [{"t": "OUR BEST TEST F1", "size": 12, "bold": True, "color": YELLOW},
          {"t": f3(best["test_f1"]), "size": 48, "bold": True, "font": HEAD, "color": PAPER},
          {"t": f"Run {best['run'].split()[0]}, all three fixes", "size": 14, "color": PAPER,
           "space_after": 24},
          {"t": "PUBLISHED SINGLE MODELS", "size": 12, "bold": True, "color": YELLOW},
          {"t": f"{lo:.2f}–{hi:.2f}", "size": 48, "bold": True, "font": HEAD, "color": PAPER},
          {"t": "on their own test sets", "size": 14, "color": PAPER}])
    x2, w2 = X0 + w1 + 0.3, 4.0
    text(s, x2, 1.5, w2, 0.45, "Why we are lower", size=20, bold=True, font=HEAD)
    nt = sum(d["split"]["train"])
    text(s, x2, 2.0, w2, 3.2,
         [{"t": f"{nt / 1000:.0f}k training photos vs "
                f"{EXTRA_FACTS['published_train_images']}", "bullet": True, "space_after": 5},
          # 640 = data.img_size in every config; src/data/dataset.py build_dataset() passes it to
          # RDDDataset, which resizes the long side to it (line 74) and pads to a square (line 86)
          {"t": f"Photos resized to {d['cfg']['data']['img_size']} px", "bullet": True,
           "space_after": 5},
          {"t": "Only the backbone pretrained", "bullet": True, "space_after": 5},
          {"t": "No ensembles", "bullet": True, "space_after": 5},
          {"t": "Our own test split, so not directly comparable", "bullet": True}], size=16)
    text(s, x2, 4.75, w2, 0.45, "Two limitations", size=20, bold=True, font=HEAD)
    text(s, x2, 5.25, w2, 1.6,
         [{"t": "Three seeds give only a rough noise estimate", "bullet": True,
           "space_after": 5},
          {"t": "'No labelled damage' may hide unlabelled cracks", "bullet": True}], size=16)
    x3 = x2 + w2 + 0.3
    w3 = XR - x3
    text(s, x3, 1.5, w3, 0.45, "What each fix did", size=20, bold=True, font=HEAD)
    r1, r3, r4 = run(d, 1), run(d, 3), run(d, 4)
    fixes = [("Strip block", "No clear effect: within seed noise", TINT, CHARCOAL),
             ("Empty roads", f"False alarms halved: {f3(r1['false_alarms_per_image'])} → "
                             f"{f3(r3['false_alarms_per_image'])} per image", YELLOW, CHARCOAL),
             ("Rare sampling", f"Transverse cracks worse: D10 AP50 "
                               f"{f3(r1['test_per_class_AP50']['D10'])} → "
                               f"{f3(r4['test_per_class_AP50']['D10'])}; cause open", CHARCOAL,
              PAPER)]
    for i, (h1, b1, fill, col) in enumerate(fixes):
        yy = 2.0 + i * 1.6
        card(s, x3, yy, w3, 1.45, fill=fill, line_color=None)
        text(s, x3 + 0.2, yy + 0.1, w3 - 0.35, 1.3,
             [{"t": h1, "size": 18, "bold": True, "font": HEAD, "color": col},
              {"t": b1, "size": 15, "color": col}])
    dk.notes(s, "Vedant",
             "Our best F1 is 0.453, below the 0.54 to 0.70 of single published models. The reasons: ab"
             "out 8,000 training photos instead of about 38,000, photos resized to 640 pixels, only ou"
             "r backbone pretrained, no ensembles, and our own test split, so the numbers aren't direc"
             "tly comparable. What each fix did: the strip block showed no clear effect, empty roads h"
             "alved false alarms, and rare sampling hurt transverse cracks. Two limitations: three see"
             "ds give only a rough noise estimate, and photos with no labelled damage may hide unlabel"
             "led cracks. We score lower than tuned YOLOs, but we can say exactly which fix changed wh"
             "at.")


def s16_questions(dk, d, img):
    s = dk.slide("Questions?", "all", dark=True, title_size=54)
    s.shapes.title.top = Inches(2.3)
    s.shapes.title.height = Inches(1.0)
    text(s, X0, 3.45, 9.5, 1.2,
         "We built our own detector, tested three fixes one at a time against seed noise, and "
         "found that training on empty roads halves false alarms.", size=20, color=PAPER)
    text(s, X0, 5.0, 9.5, 0.9,
         ["Andrea Ng · Caner Akoglu · Tanya Shah · Uday Patel · Vedant Vilas Vartak"],
         size=16, color=YELLOW)
    dk.notes(s, "Uday",
             "Thank you. In one line: training on empty roads halves false alarms. Questions?")


def s17_divider(dk, d, img):
    s = dk.slide("Backup for questions", None, dark=True, title_size=44)
    s.shapes.title.top = Inches(2.6)
    s.shapes.title.height = Inches(1.0)
    text(s, X0, 3.7, 10, 1.6,
         ["A1 Full results · A2 Seed spread · A3 Hyperparameters",
          "A4 Repeat-factor sampling · A5 Training behaviour · A6 Bugs we fixed"],
         size=18, color=PAPER)
    dk.notes(s, "Any",
             "These backup slides answer likely questions: the full results table, the seed spread, ou"
             "r hyperparameters, the repeat-factor formula, why validation loss rose while F1 improved"
             ", and the bugs we found. Jump to the one you need. Every number in the main talk can be "
             "traced to one of these slides.")


def a1_results(dk, d, img):
    s = dk.slide("A1 · Full results: Runs 3 and 5 lead on AP50 and false alarms", "results",
                 source="runs/summary.json (test split, 1,001 photos)")
    hdr = ["Run", "Step", "Thr.", "Val F1", "mAP", "AP50", "F1", "P", "R", "D00", "D10", "D20",
           "D40", "FA/img"]
    rows = [hdr]
    for r in d["runs"]:
        pc = r["test_per_class_AP50"]
        rows.append([r["run"], f"{r['checkpoint_step']:,}", f"{r['score_threshold']:.2f}",
                     f3(r["val_f1"]),
                     f3(r["test_mAP"]), f3(r["test_AP50"]), f3(r["test_f1"]),
                     f3(r["test_precision"]), f3(r["test_recall"])] +
                    [f3(pc[c]) for c in CLASSES] + [f3(r["false_alarms_per_image"])])
    cw = [1.9, 0.75, 0.62] + [0.785] * 10 + [0.935]
    table(s, X0, 1.6, sum(cw), cw, rows, size=14, row_h=0.55, name="Table: full results")
    text(s, X0, 5.1, XR - X0, 1.7,
         ["Step = checkpoint chosen by best validation F1, out of steps 3,000, 6,000 and 9,000. "
          "Thr. = score "
          "threshold picked on validation, then frozen. mAP = mean average precision over IoU "
          "0.50–0.95. AP50 = average precision at IoU 0.5. F1, P (precision) and R (recall) at "
          "IoU > 0.5. D00–D40 = AP50 per class. FA/img = false alarms per image on the 398 test "
          "photos with no labelled damage."], size=13, color=GREY)
    dk.notes(s, "Uday",
             "This is every metric for every run, on the 1,001 test photos, each at the checkpoint cho"
             "sen by validation F1. Run 3 used its step-6,000 checkpoint; the others used the last one"
             ". Precision and recall show where F1 comes from: Run 5 has the highest precision, 0.558,"
             " because it raises fewer false boxes, but slightly lower recall. mAP is low for all runs"
             " because it also demands tight boxes at high overlap. The thresholds sit between 0.49 an"
             "d 0.52, so they are comparable. Each row is one checkpoint chosen on validation and scor"
             "ed once on test.")


def a2_seeds(dk, d, img):
    sd = d["seed"]
    fa = sd["False alarms / image"]
    s = dk.slide(f"A2 · Seed noise: three identical baselines differ by up to "
                 f"{fa['range']:.3f} false alarms per image", "uday",
                 source="runs/seed_spread.json")
    rows = [["Metric (test)", "Seed 42", "Seed 43", "Seed 44", "Min", "Max", "Max − min",
             "Std"]]
    for lab, v in sd.items():
        rows.append([lab] + [f3(x) for x in v["values"]] +
                    [f3(v["min"]), f3(v["max"]), f3(v["range"]), f3(v["std"])])
    cw = [2.9, 1.2, 1.2, 1.2, 1.2, 1.2, 1.45, 1.1]
    table(s, X0, 1.6, sum(cw), cw, rows, size=15, row_h=0.5, name="Table: seed spread")
    text(s, X0, 5.75, XR - X0, 1.0,
         ["Same config, data and 9,000 steps; only the seed changes. All three chose the last "
          "checkpoint. Std = sample standard deviation over 3 seeds (rough); the min–max range is "
          "the yardstick we use."], size=13, color=GREY)
    dk.notes(s, "Uday",
             "Here is the full seed spread. We trained the baseline three times, changing only the ran"
             "dom seed, which changes the order of photos and the starting weights of our own layers. "
             "F1 moved by about 0.011 and false alarms by about 0.048 per image. Pothole AP50 is the n"
             "oisiest metric, moving by 0.038, which is why we don't trust the pothole gains. Transver"
             "se cracks are the most stable, moving only 0.006, which is why Run 4's drop to 0.236 sta"
             "nds out. With only three seeds this is a rough estimate. Any claim we make is checked ag"
             "ainst these ranges.")


def a3_hparams(dk, d, img):
    cfg = d["cfg"]
    tr = cfg["train"]
    s = dk.slide("A3 · Every run uses the same optimiser and a 9,000-step schedule", "uday",
                 source="configs/baseline.yaml, train.py")
    rows = [["Setting", "Value"],
            ["Optimiser", f"SGD, momentum {tr['momentum']}"],
            ["Learning rate", f"{tr['lr']}"],
            ["Weight decay", f"{tr['weight_decay']:.0e}".replace("e-0", "e-")],
            ["Warm-up", f"{tr['warmup_iters']} steps, linear"],
            ["Schedule", "cosine decay to 0"],
            ["Steps, batch", f"{tr['total_steps']:,} steps, batch {tr['batch_size']}"],
            ["Precision", "AMP (mixed precision)"],
            ["Gradient clip", f"{tr['grad_clip']:g}"],
            ["Image size", f"{cfg['data']['img_size']} px long side"],
            ["Focal loss", f"α {cfg['loss']['focal_alpha']}, γ {cfg['loss']['focal_gamma']:g}"]]
    table(s, X0, 1.6, 5.3, [2.1, 3.2], rows, size=15, row_h=0.43,
          aligns={0: PP_ALIGN.LEFT, 1: PP_ALIGN.LEFT}, name="Table: hyperparameters")
    steps = list(range(0, tr["total_steps"] + 1, 250))
    wu, tot, lr0 = tr["warmup_iters"], tr["total_steps"], tr["lr"]

    def lr(t):  # train.py: linear warm-up, then cosine to 0 at the last step
        if t < wu:
            return lr0 * t / wu
        return lr0 * 0.5 * (1 + math.cos(math.pi * (t - wu) / (tot - wu)))

    gf = add_chart(s, XL_CHART_TYPE.LINE, 6.4, 1.55, XR - 6.4, 4.4, [f"{t:,}" for t in steps],
                   [("Learning rate", [lr(t) for t in steps])], [INK], labels=False,
                   name="Line chart: learning-rate schedule")
    ch = gf.chart
    style_axis(ch.category_axis, title="Training step", size=12)
    ch.category_axis.tick_label_position
    style_axis(ch.value_axis, title="Learning rate", size=12, gridlines=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.tick_labels.number_format = "0.000"
    ch.value_axis.tick_labels.number_format_is_linked = False
    cax = ch.category_axis._element
    for tag, val in (("c:tickLblSkip", "6"), ("c:tickMarkSkip", "6")):
        e = OxmlElement(tag)
        e.set("val", val)
        cax.append(e)
    text(s, 6.4, 6.05, XR - 6.4, 0.75,
         "SGD = stochastic gradient descent. AMP = automatic mixed precision (faster, less GPU "
         "memory). α, γ = focal-loss weights for rare positives and easy cells.", size=12,
         color=GREY)
    dk.notes(s, "Uday",
             "Every run uses exactly these settings; only the three fix switches differ between config"
             "s. We use SGD, stochastic gradient descent, with momentum 0.9 and learning rate 0.01, wa"
             "rmed up linearly over 500 steps so the new layers don't blow up early, then decayed alon"
             "g a cosine curve to zero at step 9,000. AMP, automatic mixed precision, speeds training "
             "on our laptop GPU, and clipping gradients at 10 guards against rare huge updates. Photos"
             " are resized to 640 pixels on the long side. These settings are identical across all run"
             "s, so they cannot explain any difference between them.")


def a4_rfs(dk, d, img):
    t = d["rfs_t"]
    s = dk.slide("A4 · Repeat-factor sampling repeats pothole photos most "
                 f"({d['r_c']['D40']:.2f}×)", "andrea",
                 source="src/data/samplers.py, data/manifest.csv; one-epoch loader count")
    card(s, X0, 1.6, 5.6, 1.1, fill=CHARCOAL, line_color=None)
    text(s, X0 + 0.25, 1.68, 5.2, 0.95,
         [{"t": f"r_c = max(1, √(t / f_c)),  t = {t}", "size": 24, "bold": True, "font": HEAD,
           "color": PAPER},
          {"t": "f_c = share of damage photos that contain class c", "size": 14,
           "color": PAPER}])
    rows = [["Class", "f_c", "r_c"]] + [[c, f"{d['f_c'][c]:.3f}", f"{d['r_c'][c]:.2f}"]
                                        for c in CLASSES]
    table(s, X0, 2.95, 5.6, [2.2, 1.7, 1.7], rows, size=15, row_h=0.45,
          name="Table: repeat factors")
    text(s, X0, 5.35, 5.6, 1.3,
         ["A photo's factor is the largest r_c of its classes. Each epoch it appears ⌊r⌋ times, "
          "plus once more with probability equal to the fraction. From LVIS (Large Vocabulary "
          "Instance Segmentation, Gupta et al. 2019)."], size=12, color=GREY)
    rs = EXTRA_FACTS["rfs_class_share"]
    gf = add_chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 6.7, 1.55, XR - 6.7, 4.75, CLASSES,
                   [("Baseline (Run 1)", [round(d["base_share"][c], 1) for c in CLASSES]),
                    ("Repeat-factor sampling (Run 4)", [rs[c] for c in CLASSES])],
                   ["8D877B", YELLOW], fmt="0.0", legend=XL_LEGEND_POSITION.TOP,
                   label_pos=XL_LABEL_POSITION.OUTSIDE_END,
                   name="Column chart: class share of training boxes per epoch")
    ch = gf.chart
    ch.plots[0].gap_width = 70
    style_axis(ch.category_axis, title="Damage class", size=13)
    style_axis(ch.value_axis, title="Share of training boxes in one epoch (%)", size=13,
               gridlines=True)
    ch.value_axis.minimum_scale = 0
    ch.value_axis.maximum_scale = 50
    ch.value_axis.major_unit = 10
    ch.value_axis.tick_labels.number_format = "0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    text(s, 6.7, 6.35, XR - 6.7, 0.45, "Counted by running the real training loader for one "
         "epoch, seed 42, without training.", size=12, color=GREY)
    dk.notes(s, "Andrea",
             "Repeat-factor sampling comes from the LVIS paper. For each class we take the share of da"
             "mage photos that contain it, f_c. If that share is below the threshold t of 0.5, photos "
             "with that class are repeated by the square root of t over f_c. Longitudinal cracks are i"
             "n 57 percent of photos, so they're never repeated; potholes are in 17 percent, so pothol"
             "e photos appear 1.72 times as often. The chart shows the effect on one epoch: the pothol"
             "e share rises from 12.9 to 17.4 percent, mostly at the expense of longitudinal cracks, w"
             "hile transverse cracks stay near 20 percent. Rare sampling shifted the mix toward pothol"
             "es without starving transverse cracks.")


def a5_behaviour(dk, d, img):
    s = dk.slide("A5 · Validation loss rose after about step 3,000, yet validation F1 kept "
                 "improving", "uday", source="runs/*/log.csv, runs/summary.json")
    v1, v3 = d["val"]["run1_baseline"], d["val"]["run3_empty"]
    steps = [f"{st:,}" for st, _, _ in v1]
    assert [a for a, _, _ in v1] == [a for a, _, _ in v3]
    cw = (XR - X0 - 0.4) / 2
    gf = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, X0, 1.55, cw, 4.2, steps,
                   [("Run 1 baseline", [l for _, l, _ in v1]),
                    ("Run 3 + empty roads", [l for _, l, _ in v3])], ["5A5F66", INK],
                   labels=False, legend=XL_LEGEND_POSITION.TOP,
                   name="Line chart: validation loss by step")
    ch = gf.chart
    style_axis(ch.category_axis, title="Training step", size=12)
    style_axis(ch.value_axis, title="Validation loss (focal + GIoU + centerness)", size=12,
               gridlines=True)
    ch.value_axis.minimum_scale = 1.3
    ch.value_axis.maximum_scale = 1.6
    ch.value_axis.major_unit = 0.1
    ch.value_axis.tick_labels.number_format = "0.0"
    ch.value_axis.tick_labels.number_format_is_linked = False
    r1, r3 = run(d, 1), run(d, 3)
    ck = ["step3000", "step6000", "last"]
    gf = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, X0 + cw + 0.4, 1.55, cw, 4.2,
                   ["3,000", "6,000", "9,000"],
                   [("Run 1 baseline", [r1["val_f1_all_checkpoints"][c] for c in ck]),
                    ("Run 3 + empty roads", [r3["val_f1_all_checkpoints"][c] for c in ck])],
                   ["5A5F66", INK], legend=XL_LEGEND_POSITION.TOP, labels=False,
                   name="Line chart: validation F1 by checkpoint")
    ch = gf.chart
    s1, s3 = ch.plots[0].series
    series_labels(s1, XL_LABEL_POSITION.BELOW)
    series_labels(s3, XL_LABEL_POSITION.ABOVE)
    for ser, pos in ((s1, XL_LABEL_POSITION.ABOVE), (s3, XL_LABEL_POSITION.BELOW)):
        dl = ser.points[0].data_label          # step 3,000: Run 3 is below Run 1, so swap sides
        dl.position = pos
        dl.font.size = Pt(12)
    style_axis(ch.category_axis, title="Training step (checkpoint)", size=12)
    style_axis(ch.value_axis, title="Validation F1 (0 to 1)", size=12, gridlines=True)
    ch.value_axis.minimum_scale = 0.35
    ch.value_axis.maximum_scale = 0.52
    ch.value_axis.major_unit = 0.05
    ch.value_axis.tick_labels.number_format = "0.00"
    ch.value_axis.tick_labels.number_format_is_linked = False
    c1 = {st: c for st, _, c in v1}
    text(s, X0, 5.9, XR - X0, 0.9,
         [{"runs": [("Why both: ", {"bold": True}),
                    (f"the rise is almost all in the classification term (Run 1: "
                     f"{c1[3000]:.3f} at step 3,000 → {c1[9000]:.3f} at 9,000). Scores grow "
                     "more confident, so the few confident mistakes cost more loss, while the "
                     "ranking that F1 depends on keeps improving.", {})]}], size=14)
    dk.notes(s, "Uday",
             "A likely question: if validation loss went up, weren't we overfitting? For the baseline,"
             " validation loss is lowest around step 3,000 and then climbs, yet validation F1 rises fr"
             "om 0.428 to 0.469. Almost all of the rise is in the classification term. As training con"
             "tinues the scores get more extreme, and a few confident mistakes cost a lot of loss, whi"
             "le F1 only asks whether the right boxes rank above the threshold, and that keeps improvi"
             "ng. Run 3, with empty roads, rises much less. That's why we choose checkpoints by valida"
             "tion F1, not by loss. Loss and F1 measure different things, and we select on the one we "
             "report.")


def a6_bugs(dk, d, img):
    s = dk.slide("A6 · Three failures we hit, and how we fixed and checked each", "uday",
                 source="NOTES.md, tests/, runs/*/log.csv; team account (cuDNN)")
    rows = [["Failure", "What went wrong", "Fix", "How we checked"],
            ["Strip block dead gradient",
             "ReLU after a zero-initialised branch: its output was exactly 0, so no gradient "
             "ever reached the strip filters; Run 2 would have equalled the baseline",
             "Removed the ReLU: x + GN(h) + GN(v)",
             "Tests: non-zero gradients, output changes after one step"],
            ["Pinned-memory crash",
             "Run 5 crashed at step 3,950 with a Windows pinned-memory error in PyTorch",
             "pin_memory off in every data loader; Run 5 rerun from scratch, same seed",
             "Test checks every loader; only copy speed changes, not the data"],
            ["cuDNN crash",   # team account, 2026-12-01; the crashed run's log was overwritten
             "cuDNN execution failure mid-run (seed 43, ~step 1,400): "
             "CUDNN_STATUS_EXECUTION_FAILED. Not a code bug; the GPU was in a bad state",
             "Restarted, reran same seed; completed",
             "Rerun reached step 9,000 (its training log)"]]
    cw = [2.3, 4.6, 2.75, XR - X0 - 9.65]
    table(s, X0, 1.6, XR - X0, cw, rows, size=14, row_h=0.95,
          aligns={j: PP_ALIGN.LEFT for j in range(4)},
          bolds={(i, 0): True for i in range(1, 4)}, name="Table: bugs and fixes")
    text(s, X0, 5.9, XR - X0, 0.9,
         ["ReLU = rectified linear unit. GN = GroupNorm. Pinned memory = page-locked CPU memory "
          "for faster copies to the GPU. cuDNN = NVIDIA's CUDA Deep Neural Network library."],
         size=12, color=GREY)
    dk.notes(s, "Uday",
             "Three failures worth knowing. First, the strip block: we put a ReLU after a branch that "
             "starts at exactly zero, and ReLU passes no gradient at zero, so the block never learned."
             " A test caught it; we removed the ReLU. Second, Run 5 crashed at step 3,950 with a Windo"
             "ws pinned-memory error; we turned pinned memory off and reran it with the same seed. Thi"
             "rd, the seed-43 baseline crashed around step 1,400 with a cuDNN execution failure. That "
             "was the GPU in a bad state, not our code: we restarted the laptop, reran the same seed, "
             "and it completed. Each failure was fixed and checked, so none of them affects our result"
             "s.")


SLIDES = [s01_title, s02_team, s03_problems, s04_published, s05_data, s06_architecture, s07_levels,
          s08_assign, s09_differ, s10_fixes, s11_fair, s12_headline, s13_real_noise, s14_examples,
          s15_conclusion, s16_questions, s17_divider, a1_results, a2_seeds, a3_hparams, a4_rfs,
          a5_behaviour, a6_bugs]
N_MAIN = 16


def build(out=OUT):
    d = load_data()
    img = make_images(d)
    dk = Deck()
    for f in SLIDES:
        f(dk, d, img)
    dk.prs.save(out)
    return dk


def main():
    dk = build()
    main_words = sum(v for k, v in dk.notes_words.items() if k <= N_MAIN)
    print(f"wrote {OUT}: {dk.n} slides ({N_MAIN} main + {dk.n - N_MAIN} backup)")
    for k, v in dk.notes_words.items():
        print(f"  slide {k:2d}: {v:4d} words of notes")
    print(f"main slides: {main_words} words = {main_words / 150:.1f} min at 150 words/min")


if __name__ == "__main__":
    main()
