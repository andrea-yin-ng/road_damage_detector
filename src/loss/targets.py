"""FCOS target assignment.  (OWNER: loss role)  -- OURS, written from scratch

Uses the "points" and "strides" from RoadDamageDetector.forward(), so the targets line up with
the predictions cell for cell (and with predict()'s decode).

Rule (Tian et al., FCOS 2019), per grid cell with centre (x, y) on level i:
    l = x - x1, t = y - y1, r = x2 - x, b = y2 - y        (distances to the box sides)
    positive for a box if  min(l,t,r,b) > 0                (centre strictly inside the box)
                     and   lo_i <= max(l,t,r,b) < hi_i     (box size fits this level)
    SIZE_RANGES: P3 [0,64)  P4 [64,128)  P5 [128,256)  P6 [256,512)  P7 [512,inf)
    Half-open ranges, so a distance of exactly 64 belongs to P4 only.
    If a cell is positive for several boxes, it takes the smallest-area box
    (exact area ties go to the box listed first).

Nearest-cell fallback (on by default, fallback=True): a thin box can fall between the cell
centres of the level its size picks and get no positive cell at all (2.3% of train boxes did).
After the normal rule, each such box (smallest first) gets the P3 cell nearest its centre, even
outside P3's size range, unless that cell is already positive for another box. Distances that
come out <= 0 (the cell centre can sit just outside a very thin box) are set to 1 px so the box
loss stays valid; normal positives are always > 0 and are untouched.

Cell order: levels concatenated P3..P7, each level row-major (y, then x), the same order as
points[lvl] and as pred[lvl].flatten(2) -- use concat_levels() on the predictions to match.

Output of assign_targets (N = total cells over all levels, B = batch size):
    "labels"   LongTensor [B, N]     class 0..C-1, or C (= num_classes) for background
    "reg"      FloatTensor [B, N, 4] ltrb target in resized-image pixels (0 for background),
                                      same units as the head's "reg" output
    "pos"      BoolTensor [B, N]     positive mask
    "gt_index" LongTensor [B, N]     index of the assigned box in that image's target, -1 if none
    "fallback" BoolTensor [B, N]     True for cells made positive by the nearest-cell fallback
"""
import math

import torch

SIZE_RANGES = ((0, 64), (64, 128), (128, 256), (256, 512), (512, math.inf))


def concat_levels(per_level):
    """List of [B, K, H, W] (one per level) -> [B, N, K], in the same cell order as the targets."""
    return torch.cat([p.flatten(2).transpose(1, 2) for p in per_level], dim=1)


def _level_bounds(points, size_ranges, device):
    """Per-cell lower / upper size bound [N] from the per-level lists."""
    lo = torch.cat([torch.full((len(p),), float(r[0]), device=device)
                    for p, r in zip(points, size_ranges)])
    hi = torch.cat([torch.full((len(p),), float(r[1]), device=device)
                    for p, r in zip(points, size_ranges)])
    return lo, hi


MIN_FALLBACK_DIST = 1.0  # px; replaces distances <= 0 on fallback cells


def assign_single(pts, lo, hi, boxes, labels, num_classes=4, fallback_cells=None):
    """One image. pts [N, 2], lo/hi [N], boxes [M, 4] xyxy, labels [M].
    fallback_cells: LongTensor of cell indices the fallback may use (P3), or None to turn it off.
    Returns labels [N], reg [N, 4], pos [N], gt_index [N], fallback [N]."""
    n = pts.shape[0]
    device = pts.device
    boxes = boxes.to(device=device, dtype=torch.float32).reshape(-1, 4)
    labels = labels.to(device=device, dtype=torch.long).reshape(-1)
    if boxes.shape[0] == 0:
        return (torch.full((n,), num_classes, dtype=torch.long, device=device),
                torch.zeros((n, 4), device=device),
                torch.zeros((n,), dtype=torch.bool, device=device),
                torch.full((n,), -1, dtype=torch.long, device=device),
                torch.zeros((n,), dtype=torch.bool, device=device))

    x, y = pts[:, 0:1], pts[:, 1:2]                                    # [N, 1]
    ltrb = torch.stack([x - boxes[:, 0], y - boxes[:, 1],
                        boxes[:, 2] - x, boxes[:, 3] - y], dim=2)     # [N, M, 4]
    inside = ltrb.min(dim=2).values > 0
    m = ltrb.max(dim=2).values
    fits = (m >= lo[:, None]) & (m < hi[:, None])
    ok = inside & fits                                                 # [N, M]

    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])   # [M]
    cand = torch.where(ok, area[None, :].expand_as(ok), torch.full_like(m, math.inf))
    best_area, idx = cand.min(dim=1)                                   # first index on ties
    pos = torch.isfinite(best_area)

    reg = ltrb[torch.arange(n, device=device), idx]
    reg = torch.where(pos[:, None], reg, torch.zeros_like(reg))
    cls = torch.where(pos, labels[idx], torch.full_like(idx, num_classes))
    gt = torch.where(pos, idx, torch.full_like(idx, -1))
    fb = torch.zeros_like(pos)

    if fallback_cells is not None:
        counts = torch.bincount(gt[pos], minlength=boxes.shape[0])
        missing = (counts == 0).nonzero().flatten()
        if missing.numel():
            missing = missing[area[missing].argsort(stable=True)]           # smallest first
            cpts = pts[fallback_cells]
            centres = (boxes[:, :2] + boxes[:, 2:]) / 2
            for k in missing.tolist():
                j = fallback_cells[((cpts - centres[k]) ** 2).sum(1).argmin()]
                if pos[j]:
                    continue                                                # taken by another box
                pos[j], gt[j], cls[j], fb[j] = True, k, labels[k], True
                d = ltrb[j, k]
                reg[j] = torch.where(d <= 0, torch.full_like(d, MIN_FALLBACK_DIST), d)
    return cls, reg, pos, gt, fb


def assign_targets(points, strides, targets, num_classes=4, size_ranges=SIZE_RANGES,
                   fallback=True):
    """points / strides: from the detector's forward output. targets: list of dataset target
    dicts (need "boxes" [M,4] xyxy in resized-image pixels and "labels" [M]).
    fallback: give boxes with no positive cell their nearest P3 cell (see module docstring)."""
    if len(points) != len(strides) or len(points) != len(size_ranges):
        raise ValueError(f"{len(points)} point levels, {len(strides)} strides, "
                         f"{len(size_ranges)} size ranges: must all match")
    device = points[0].device
    pts = torch.cat(points, dim=0)
    lo, hi = _level_bounds(points, size_ranges, device)
    p3 = torch.arange(len(points[0]), device=device) if fallback else None  # P3 = densest level
    out = [assign_single(pts, lo, hi, t["boxes"], t["labels"], num_classes, p3) for t in targets]
    cls, reg, pos, gt, fb = (torch.stack(v, 0) for v in zip(*out))
    return {"labels": cls, "reg": reg, "pos": pos, "gt_index": gt, "fallback": fb}


def draw_assignment(points, strides, boxes, gt_index, path, img_size=640, image=None):
    """Debug picture: one panel per level, boxes outlined, each positive cell filled (one
    stride-sized square around its centre) in its box's colour. gt_index: [N] for one image."""
    from PIL import Image, ImageDraw

    colors = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180)]
    gt_index = gt_index.cpu()
    boxes = boxes.cpu().tolist()
    panels, start = [], 0
    for lvl, (p, s) in enumerate(zip(points, strides)):
        base = image.copy() if image is not None else Image.new("RGB", (img_size, img_size), (40, 40, 40))
        base = base.convert("RGBA")
        over = Image.new("RGBA", base.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        g = gt_index[start:start + len(p)]
        for (cx, cy), k in zip(p.cpu().tolist(), g.tolist()):
            if k >= 0:
                c = colors[k % len(colors)]
                dr.rectangle([cx - s / 2, cy - s / 2, cx + s / 2 - 1, cy + s / 2 - 1],
                             fill=c + (110,), outline=c + (255,))
                dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 255, 255, 255))
        for k, b in enumerate(boxes):
            dr.rectangle(b, outline=colors[k % len(colors)] + (255,), width=3)
        lo, hi = SIZE_RANGES[lvl]
        dr.text((8, 8), f"P{lvl + 3}  stride {s}  size [{lo}, {hi})  positives {int((g >= 0).sum())}",
                fill=(255, 255, 255, 255))
        panels.append(Image.alpha_composite(base, over).convert("RGB"))
        start += len(p)
    sheet = Image.new("RGB", (img_size * len(panels), img_size), (0, 0, 0))
    for i, im in enumerate(panels):
        sheet.paste(im, (i * img_size, 0))
    sheet.save(path)
    return path
