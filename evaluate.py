"""Evaluate a checkpoint:  python evaluate.py --config configs/baseline.yaml --ckpt runs/run1_baseline/last.pt

1. Predict on the VAL split; pick the score threshold that maximises F1 (IoU > 0.5, class match).
2. Freeze that threshold and predict on the TEST split.
3. Test metrics, all in original image coordinates:
       COCO mAP@[.5:.95], AP50, AP75, APs/APm/APl, per-class AP50 and AP   (no threshold)
       F1 / precision / recall at IoU 0.5                                   (frozen threshold)
       false alarms per image on images with no labelled damage             (frozen threshold)
4. Write <out-dir>/test_metrics.json (incl. threshold, torch version, git commit, checkpoint
   step) and <out-dir>/test_examples.png (12 test images, real vs predicted boxes).
   <out-dir> defaults to the checkpoint's folder. --tag T names them test_metrics_T.json and
   test_examples_T.png instead, so several checkpoints of one run don't overwrite each other.

Ground truth comes straight from the manifest (original pixels), not from the resized dataset
targets, so nothing is clipped or dropped. Val/test use every image (damage and empty) for every
run. --limit N (debug only) uses the first N images of each split.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CLASS_NAMES, build_dataset, collate_fn
from src.eval.metrics import choose_threshold, coco_map, f1_at_iou, false_alarms_per_image
from src.model.detector import RoadDamageDetector
from train import git_commit

PRED_SCORE_FLOOR = 0.05   # predictions below this are dropped before any metric


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = {"model": dict(ck["config"]["model"], pretrained=False),
            "eval": ck["config"].get("eval", {})}
    model = RoadDamageDetector(mcfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_split(model, cfg, split, device, batch_size, num_workers, limit=None):
    """Returns preds, gts, sizes, image_paths (all keyed by manifest row index)."""
    ds = build_dataset(cfg, split, only_damage=False)            # augmentation is off for val/test
    sub = Subset(ds, range(min(limit, len(ds)))) if limit else ds
    loader = DataLoader(sub, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                        num_workers=num_workers, persistent_workers=False,
                        pin_memory=False)   # pinned memory crashes on Windows (see NOTES.md)
    amp = device.type == "cuda"
    preds = {}
    for x, targets in loader:
        with torch.autocast(device.type, enabled=amp):
            out = model.predict(x.to(device, non_blocking=True),
                                scales=[t["scale"] for t in targets],
                                orig_sizes=[t["orig_size"] for t in targets],
                                score_thresh=PRED_SCORE_FLOOR)
        for t, p in zip(targets, out):
            preds[t["image_id"]] = {k: v.float().cpu().numpy() if k != "labels" else v.cpu().numpy()
                                    for k, v in p.items()}
    gts, sizes, paths = {}, {}, {}
    rows = range(len(sub)) if limit else range(len(ds))
    for i in rows:
        row = ds.df.iloc[i]
        img_id = int(ds.orig_index[i])
        boxes, labels = ds._load_boxes(row)
        gts[img_id] = {"boxes": boxes, "labels": labels}
        sizes[img_id] = (int(row["height"]), int(row["width"]))
        paths[img_id] = ds.image_path(row["image"])
    return preds, gts, sizes, paths


def pick_examples(gts, n=12, n_empty=3, seed=42):
    """Fixed choice (same for every run): n - n_empty damage images + n_empty empty ones."""
    rng = np.random.default_rng(seed)
    dmg = sorted(i for i, g in gts.items() if len(g["boxes"]))
    emp = sorted(i for i, g in gts.items() if not len(g["boxes"]))
    n_empty = min(n_empty, len(emp))
    pick_d = rng.choice(dmg, min(n - n_empty, len(dmg)), replace=False).tolist() if dmg else []
    pick_e = rng.choice(emp, n_empty, replace=False).tolist() if n_empty else []
    return [int(i) for i in pick_d + pick_e]


def draw_examples(ids, preds, gts, paths, thresh, path, tile=400, cols=4):
    """Grid of test images: real boxes in white, predictions (score >= thresh) in class colours."""
    from PIL import Image, ImageDraw

    colors = ["#e6194b", "#ffe119", "#42d4f4", "#f032e6"]
    rows = max(1, int(np.ceil(len(ids) / cols)))
    head, foot = 22, 30
    sheet = Image.new("RGB", (cols * tile, rows * (tile + head) + foot), "white")
    for n, i in enumerate(ids):
        img = Image.open(paths[i]).convert("RGB")
        s = tile / max(img.size)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))))
        canvas = Image.new("RGB", (tile, tile), (60, 60, 60))
        canvas.paste(img, (0, 0))
        dr = ImageDraw.Draw(canvas)
        for b in gts[i]["boxes"]:
            dr.rectangle([v * s for v in b], outline="white", width=3)
        p = preds.get(i, {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, int)})
        keep = p["scores"] >= thresh
        for b, sc, l in zip(p["boxes"][keep], p["scores"][keep], p["labels"][keep]):
            bb = [v * s for v in b]
            dr.rectangle(bb, outline=colors[int(l)], width=2)
            txt = f"{CLASS_NAMES[int(l)]} {sc:.2f}"
            dr.rectangle([bb[0], bb[1], bb[0] + 6 * len(txt) + 4, bb[1] + 11], fill=colors[int(l)])
            dr.text((bb[0] + 2, bb[1]), txt, fill="black")
        x0, y0 = (n % cols) * tile, (n // cols) * (tile + head)
        ImageDraw.Draw(sheet).text(
            (x0 + 4, y0 + 5), f"{os.path.basename(paths[i])}  real {len(gts[i]['boxes'])}  "
            f"pred {int(keep.sum())}", fill="black")
        sheet.paste(canvas, (x0, y0 + head))
    ImageDraw.Draw(sheet).text(
        (6, rows * (tile + head) + 9),
        f"white = real box;  coloured = prediction with score >= {thresh:.2f} "
        f"(red D00, yellow D10, cyan D20, magenta D40)", fill="black")
    sheet.save(path)
    return path


def evaluate(config, ckpt, out_dir=None, device=None, limit=None, batch_size=None,
             num_workers=None, tag=None):
    with open(config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = out_dir or os.path.dirname(os.path.abspath(ckpt))
    os.makedirs(out_dir, exist_ok=True)
    bs = batch_size or cfg["train"]["batch_size"]
    nw = cfg["data"].get("num_workers", 0) if num_workers is None else num_workers
    model, ck = load_model(ckpt, device)
    if ck["config"]["model"] != cfg["model"]:
        print("WARNING: --config model section differs from the checkpoint's; "
              "the model is built from the checkpoint's own config")
    t0 = time.time()

    val_p, val_g, _, _ = predict_split(model, cfg, "val", device, bs, nw, limit)
    thresh, val_at, curve = choose_threshold(val_p, val_g)
    print(f"val: {len(val_g)} images, best F1 {val_at['f1']:.4f} at score >= {thresh:.2f} (frozen)")

    test_p, test_g, test_s, test_paths = predict_split(model, cfg, "test", device, bs, nw, limit)
    coco = coco_map(test_p, test_g, test_s)
    f1 = f1_at_iou(test_p, test_g, thresh)
    fa = false_alarms_per_image(test_p, test_g, thresh)

    sha, dirty = git_commit()
    res = {
        "checkpoint": os.path.abspath(ckpt), "checkpoint_step": ck.get("step"),
        "run_name": ck["config"].get("name"), "config": config,
        "git_commit": sha, "git_dirty": dirty, "torch": torch.__version__, "device": str(device),
        "limit": limit, "seconds": round(time.time() - t0, 1),
        "score_threshold": thresh,
        "score_threshold_rule": "max F1 (IoU > 0.5, class match) on val over 0.05..0.95 step "
                                "0.01; frozen and applied to test",
        "val": {"n_images": len(val_g), "at_threshold": val_at,
                "f1_curve": [[t, round(v, 5)] for t, v in curve]},
        "test": {"n_images": len(test_g),
                 "n_boxes": int(sum(len(g["boxes"]) for g in test_g.values())),
                 "coco": coco, "f1_iou50": f1, "false_alarms": fa},
    }
    suffix = f"_{tag}" if tag else ""
    res["tag"] = tag
    metrics_path = os.path.join(out_dir, f"test_metrics{suffix}.json")
    examples_path = os.path.join(out_dir, f"test_examples{suffix}.png")
    with open(metrics_path, "w") as f:
        json.dump(res, f, indent=2)
    ex = pick_examples(test_g)
    draw_examples(ex, test_p, test_g, test_paths, thresh, examples_path)

    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
    print(f"test: {len(test_g)} images | mAP {fmt(coco['mAP'])}  AP50 {fmt(coco['AP50'])}  "
          f"F1 {f1['f1']:.4f} (P {f1['precision']:.3f} R {f1['recall']:.3f})  "
          f"false alarms/img {fa['false_alarms_per_image']:.3f} on {fa['n_empty_images']} empty images")
    print("per-class AP50: " + "  ".join(f"{c} {fmt(v)}" for c, v in coco["per_class_AP50"].items()))
    print(f"wrote {metrics_path} and {examples_path}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None, help="default: runs/<config name>/last.pt")
    ap.add_argument("--out-dir", default=None, help="default: the checkpoint's folder")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N images per split (debug)")
    ap.add_argument("--tag", default=None, help="write test_metrics_<tag>.json / test_examples_<tag>.png")
    a = ap.parse_args(argv)
    ckpt = a.ckpt
    if ckpt is None:
        with open(a.config) as f:
            ckpt = os.path.join("runs", yaml.safe_load(f)["name"], "last.pt")
    return evaluate(a.config, ckpt, a.out_dir, a.device, a.limit, a.batch_size, a.num_workers,
                    a.tag)


if __name__ == "__main__":
    main()
