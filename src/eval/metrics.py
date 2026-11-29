"""Evaluation metrics.  (OWNER: eval role)

Everything works in ORIGINAL image coordinates (model.predict already undoes the resize).

Data format (keys are image ids, e.g. the manifest row index):
    preds[id] = {"boxes": float [K, 4] xyxy, "scores": float [K], "labels": int [K] in 0..3}
    gts[id]   = {"boxes": float [M, 4] xyxy, "labels": int [M]}       (M may be 0)
    sizes[id] = (height, width)                                        (only coco_map needs it)
Every gt image must be listed in gts, including images with no boxes; preds may miss images.

coco_map               mAP@[.5:.95], AP50, per-class AP50 (+ APs/APm/APl), via pycocotools.
f1_at_iou              CRDDC'2022 F1 (Arya et al. 2022, Sec. III-B): a prediction is a true
                       positive if its label matches a ground-truth box's label AND IoU > 0.5
                       (strictly). TP / FP / FN are pooled over all images and classes.
                       Duplicates: each ground-truth box can be matched once; predictions are
                       matched greedily from the highest score down, each to the unmatched
                       same-class box it overlaps most. Extra predictions are false positives
                       (the paper does not spell this out; this is the standard rule).
false_alarms_per_image boxes with score >= threshold on images with NO labelled box, divided by
                       the number of such images.
choose_threshold       the score threshold (grid 0.05..0.95, step 0.01) that maximises F1; pick it
                       on VAL, freeze it, then apply it to TEST.

Because matching goes from the highest score down, the matching for "scores >= t" is exactly
the top part of the matching at the lowest score. So match_predictions runs once and every
threshold is then just a count.
"""
import contextlib
import io

import numpy as np

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _np(x, dtype):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _boxes(d):
    return _np(d["boxes"], np.float64).reshape(-1, 4)


def box_iou(a, b):
    """a [N, 4], b [M, 4] xyxy -> IoU [N, M]."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clip(0).prod(axis=2)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_predictions(preds, gts, iou_thresh=0.5):
    """Greedy, score-ordered, class-aware matching over all images.
    Returns (scores [P], is_tp [P] bool, n_gt int) for every prediction."""
    all_scores, all_tp, n_gt = [], [], 0
    for img_id, g in gts.items():
        gb, gl = _boxes(g), _np(g["labels"], np.int64).reshape(-1)
        n_gt += len(gb)
        p = preds.get(img_id)
        if p is None or len(_boxes(p)) == 0:
            continue
        pb, ps, pl = _boxes(p), _np(p["scores"], np.float64).reshape(-1), _np(p["labels"], np.int64).reshape(-1)
        order = np.argsort(-ps, kind="stable")
        pb, ps, pl = pb[order], ps[order], pl[order]
        tp = np.zeros(len(pb), bool)
        if len(gb):
            iou = box_iou(pb, gb)
            iou[pl[:, None] != gl[None, :]] = 0.0          # class must match
            taken = np.zeros(len(gb), bool)
            for i in range(len(pb)):
                cand = np.where(taken, -1.0, iou[i])
                j = int(cand.argmax())
                if cand[j] > iou_thresh:                    # strictly greater, as in CRDDC
                    taken[j], tp[i] = True, True
        all_scores.append(ps)
        all_tp.append(tp)
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    is_tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
    return scores, is_tp, n_gt


def _f1_from_counts(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def f1_at_iou(preds, gts, score_thresh, iou_thresh=0.5):
    """CRDDC F1 using only predictions with score >= score_thresh."""
    scores, is_tp, n_gt = match_predictions(preds, gts, iou_thresh)
    keep = scores >= score_thresh
    tp = int(is_tp[keep].sum())
    return _f1_from_counts(tp, int(keep.sum()) - tp, n_gt - tp)


def choose_threshold(preds, gts, thresholds=DEFAULT_THRESHOLDS, iou_thresh=0.5):
    """Score threshold with the highest F1 (ties -> the lowest threshold).
    Returns (threshold, metrics at it, [(t, f1), ...] for every candidate)."""
    scores, is_tp, n_gt = match_predictions(preds, gts, iou_thresh)
    curve, best = [], None
    for t in thresholds:
        keep = scores >= t
        tp = int(is_tp[keep].sum())
        m = _f1_from_counts(tp, int(keep.sum()) - tp, n_gt - tp)
        curve.append((float(t), m["f1"]))
        if best is None or m["f1"] > best[1]["f1"]:
            best = (float(t), m)
    return best[0], best[1], curve


def false_alarms_per_image(preds, gts, score_thresh):
    """Boxes with score >= score_thresh on images with no labelled box / number of such images."""
    empty = [i for i, g in gts.items() if len(_boxes(g)) == 0]
    n_boxes = 0
    for i in empty:
        p = preds.get(i)
        if p is not None:
            n_boxes += int((_np(p["scores"], np.float64) >= score_thresh).sum())
    return {"false_alarms_per_image": n_boxes / len(empty) if empty else 0.0,
            "n_empty_images": len(empty), "n_boxes_on_empty": n_boxes}


def coco_map(preds, gts, sizes):
    """COCO-style AP with pycocotools (all predictions, no score threshold; at most 100 per
    image, COCO's default). Classes with no ground truth in this split get AP None."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ids = list(gts.keys())
    images, anns = [], []
    for i in ids:
        h, w = sizes[i]
        images.append({"id": int(i), "height": int(h), "width": int(w)})
        for b, l in zip(_boxes(gts[i]), _np(gts[i]["labels"], np.int64).reshape(-1)):
            bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            anns.append({"id": len(anns) + 1, "image_id": int(i), "category_id": int(l) + 1,
                         "bbox": [float(b[0]), float(b[1]), bw, bh], "area": bw * bh,
                         "iscrowd": 0})
    dets = []
    for i in ids:
        p = preds.get(i)
        if p is None:
            continue
        for b, s, l in zip(_boxes(p), _np(p["scores"], np.float64).reshape(-1),
                           _np(p["labels"], np.int64).reshape(-1)):
            dets.append({"image_id": int(i), "category_id": int(l) + 1, "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})

    empty = {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0,
             "per_class_AP50": {c: 0.0 for c in CLASS_NAMES},
             "per_class_AP": {c: 0.0 for c in CLASS_NAMES}}
    gt_classes = {a["category_id"] for a in anns}
    if not anns or not dets:
        for c in range(len(CLASS_NAMES)):
            if c + 1 not in gt_classes:
                empty["per_class_AP50"][CLASS_NAMES[c]] = None
                empty["per_class_AP"][CLASS_NAMES[c]] = None
        return empty

    with contextlib.redirect_stdout(io.StringIO()):            # pycocotools prints a lot
        gt = COCO()
        gt.dataset = {"images": images, "annotations": anns,
                      "categories": [{"id": k + 1, "name": n} for k, n in enumerate(CLASS_NAMES)]}
        gt.createIndex()
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, iouType="bbox")
        ev.params.imgIds = [int(i) for i in ids]
        ev.evaluate(); ev.accumulate(); ev.summarize()

    def clean(v):
        return None if v < 0 else float(v)

    prec = ev.eval["precision"]                                # [T, R, K, A, M]
    per50, per = {}, {}
    for k, name in enumerate(CLASS_NAMES):
        p50 = prec[0, :, k, 0, -1]
        pall = prec[:, :, k, 0, -1]
        per50[name] = float(p50.mean()) if (p50 > -1).all() else None
        per[name] = float(pall[pall > -1].mean()) if (pall > -1).any() else None
    s = ev.stats
    return {"mAP": clean(s[0]), "AP50": clean(s[1]), "AP75": clean(s[2]), "APs": clean(s[3]),
            "APm": clean(s[4]), "APl": clean(s[5]), "per_class_AP50": per50, "per_class_AP": per}
