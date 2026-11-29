"""Train one run:  python train.py --config configs/baseline.yaml   (OWNER: everyone; keep it small)

Trains for exactly cfg["train"]["total_steps"] optimizer steps (never epochs), so all five runs
see the same number of updates. When the loader runs out it is restarted with set_epoch(e + 1).

    SGD (momentum, weight decay from the config), linear warmup for warmup_iters, then cosine
    decay to zero; AMP on CUDA; gradient clipping (grad_clip).
    Every val_every steps (default 1000) and at the last step: validation loss on the val split.
    Writes to runs/<name>/:
        log.csv          one row per step: lr, losses, grad norm (+ val losses on val steps)
        results.json     config, seed, git commit, device, final losses
        step_<k>.pt      checkpoint every ckpt_every steps (default 3000)
        last.pt          checkpoint at the end
        loss_curve.png   plot of log.csv

Debug:  python train.py --config configs/baseline.yaml --overfit 16 --steps 500 --warmup 50
    trains on the first 16 training images with no augmentation, writes to runs/<name>_overfit16/,
    uses those same 16 images as the "val" set, and also saves overfit_pred.png (real boxes next
    to predicted boxes for image 0). Loss should head toward zero.

Windows: num_workers > 0 needs the `if __name__ == "__main__"` guard at the bottom (spawned
workers re-import this file); workers are persistent so restarting the loader each epoch is cheap.
"""
import argparse
import copy
import csv
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CLASS_NAMES, build_dataset, collate_fn
from src.data.samplers import build_train_loader
from src.loss.losses import FCOSLoss
from src.model.detector import RoadDamageDetector

LOG_FIELDS = ["step", "epoch", "lr", "loss", "cls", "box", "ctr", "num_pos", "grad_norm",
              "val_loss", "val_cls", "val_box", "val_ctr", "seconds"]


# --- small pieces (tested in tests/test_train.py) -------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_factor(step, warmup, total):
    """Multiplier on the base lr for 0-based `step`: linear warmup to 1 over `warmup` steps,
    then cosine decay that reaches 0 at step == total."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def set_epoch(loader, epoch):
    """Tell whichever sampler the loader uses which epoch it is (no-op for a plain shuffle,
    whose seeded generator already moves on by itself)."""
    for s in (loader.batch_sampler, loader.sampler):
        if hasattr(s, "set_epoch"):
            s.set_epoch(epoch)
            return


def step_batches(loader, total_steps):
    """Yield (epoch, batch) exactly total_steps times, restarting the loader with
    set_epoch(next) whenever it runs out."""
    step, epoch = 0, 0
    while True:
        set_epoch(loader, epoch)
        got_any = False
        for batch in loader:
            got_any = True
            yield epoch, batch
            step += 1
            if step == total_steps:
                return
        if not got_any:
            raise RuntimeError("train loader yielded no batches (dataset smaller than batch size?)")
        epoch += 1


def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _loader_kwargs(cfg):
    nw = cfg["data"].get("num_workers", 0)
    return dict(collate_fn=collate_fn, num_workers=nw, persistent_workers=nw > 0,
                pin_memory=False)   # pinned memory crashes on Windows (CachingHostAllocator free())


def build_overfit_loader(cfg, n):
    """First n images of the run's training pool, augmentation off, reshuffled each pass."""
    only_damage = float(cfg["sampling"].get("empty_fraction", 0) or 0) == 0
    ds = build_dataset(cfg, "train", only_damage=only_damage)
    ds.train = False                                     # no colour jitter, no flip
    sub = Subset(ds, list(range(min(n, len(ds)))))
    bs = min(cfg["train"]["batch_size"], len(sub))
    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    loader = DataLoader(sub, batch_size=bs, shuffle=True, generator=g, drop_last=False,
                        **_loader_kwargs(cfg))
    return loader, sub


def build_val_loader(cfg, dataset=None):
    """Whole val split (damage + empty images, the same for every run), no augmentation."""
    ds = dataset if dataset is not None else build_dataset(cfg, "val", only_damage=False)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                      **_loader_kwargs(cfg))


@torch.no_grad()
def validation_loss(model, crit, loader, device, amp):
    """Mean of the per-batch losses (each already normalised by its positive cells)."""
    was_training = model.training
    model.eval()
    sums, n = {"loss": 0.0, "cls": 0.0, "box": 0.0, "ctr": 0.0}, 0
    for x, targets in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            out = model(x)
        r = crit(out, targets)                           # loss maths runs in float32
        for k in sums:
            sums[k] += float(r[k])
        n += 1
    model.train(was_training)
    return {k: v / max(n, 1) for k, v in sums.items()}


def save_checkpoint(path, model, opt, scaler, sched, step, cfg):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(), "scheduler": sched.state_dict(),
                "step": step, "config": cfg}, path)


# --- pictures ---------------------------------------------------------------------------
def plot_log(csv_path, png_path, title=""):
    """Loss terms (log scale) on top, learning rate below: two charts, never two y-axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(csv_path)
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    series = [("loss", "total", "#257de0"), ("cls", "cls (focal)", "#f47230"),
              ("box", "box (GIoU)", "#00b894"), ("ctr", "centerness (BCE)", "#f2a600")]
    fig, (ax, ax_lr) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})
    for a in (ax, ax_lr):
        a.set_facecolor("white")
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(ink2)
        a.tick_params(colors=ink2, labelsize=9)
        a.grid(True, color=grid, linewidth=0.8)
        a.set_axisbelow(True)
    smooth = max(1, len(df) // 50)
    ends = []
    for col, label, color in series:
        y = df[col].rolling(smooth, min_periods=1).mean()
        ax.plot(df["step"], y, color=color, linewidth=2, label=label)
        ends.append([math.log10(max(y.iloc[-1], 1e-12)), f"{df[col].iloc[-smooth:].mean():.3f}"])
    # end-of-line values, pushed apart so close lines (e.g. total vs centerness) don't overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.09)
    for logy, txt in ends:
        ax.annotate(txt, (df["step"].iloc[-1], 10 ** logy), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=ink,
                    annotation_clip=False)
    if "val_loss" in df and df["val_loss"].notna().any():
        v = df[df["val_loss"].notna()]
        ax.plot(v["step"], v["val_loss"], linestyle="none", marker="o", markersize=8,
                markerfacecolor="white", markeredgecolor="#257de0", markeredgewidth=2,
                label="total, validation")
    ax.set_yscale("log")
    ax.set_ylabel(f"loss (log scale, {smooth}-step mean)" if smooth > 1 else "loss (log scale)",
                  color=ink2, fontsize=10)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="lower left")
    ax.set_title(title, color=ink, fontsize=12, loc="left")
    ax_lr.plot(df["step"], df["lr"], color="#257de0", linewidth=2)
    ax_lr.set_ylabel("learning rate", color=ink2, fontsize=10)
    ax_lr.set_xlabel("step", color=ink2, fontsize=10)
    ax_lr.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(png_path, dpi=120, facecolor="white")
    plt.close(fig)
    return png_path


@torch.no_grad()
def draw_prediction(model, dataset, index, device, path, score_thresh=0.3):
    """Original image twice, side by side: real boxes (left) and predicted boxes with scores
    (right), both in original image coordinates (so predict()'s resize-undo is checked too)."""
    from PIL import Image, ImageDraw

    base_ds = dataset.dataset if isinstance(dataset, Subset) else dataset
    row_idx = dataset.indices[index] if isinstance(dataset, Subset) else index
    x, t = dataset[index]
    row = base_ds.df.iloc[row_idx]
    img = Image.open(base_ds.image_path(row["image"])).convert("RGB")
    gt_boxes, gt_labels = base_ds._load_boxes(row)

    was_training = model.training
    model.eval()
    pred = model.predict(x[None].to(device), scales=[t["scale"]], orig_sizes=[t["orig_size"]])[0]
    model.train(was_training)
    keep = pred["scores"] >= score_thresh

    colors = ["#e6194b", "#ffe119", "#42d4f4", "#f032e6"]
    w = max(2, round(max(img.size) / 300))
    panels = []
    for title, boxes, labels, scores in (
            ("real boxes", gt_boxes.tolist(), gt_labels.tolist(), None),
            (f"predicted (score >= {score_thresh})", pred["boxes"][keep].cpu().tolist(),
             pred["labels"][keep].cpu().tolist(), pred["scores"][keep].cpu().tolist())):
        im = img.copy()
        dr = ImageDraw.Draw(im)
        for i, (b, l) in enumerate(zip(boxes, labels)):
            dr.rectangle(b, outline=colors[l], width=w)
            txt = CLASS_NAMES[l] + (f" {scores[i]:.2f}" if scores is not None else "")
            dr.rectangle([b[0], b[1] - 12, b[0] + 7 * len(txt), b[1]], fill=colors[l])
            dr.text((b[0] + 2, b[1] - 12), txt, fill="black")
        dr.rectangle([0, 0, 8 * len(title) + 10, 18], fill="black")
        dr.text((5, 3), f"{title}: {len(boxes)}", fill="white")
        panels.append(im)
    sheet = Image.new("RGB", (img.width * 2 + 10, img.height), "white")
    sheet.paste(panels[0], (0, 0))
    sheet.paste(panels[1], (img.width + 10, 0))
    sheet.save(path)
    return path


def most_boxes(subset):
    """Index (within the overfit Subset) of the image with the most real boxes: the most
    informative one to draw."""
    counts = [len(subset.dataset._load_boxes(subset.dataset.df.iloc[i])[0]) for i in subset.indices]
    return int(np.argmax(counts))


# --- training loop ----------------------------------------------------------------------
def train(cfg, overfit=None, steps=None, warmup=None, out_dir="runs", device=None, log_every=50):
    """Returns the run directory. steps / warmup override the config (debug runs only; the
    values actually used are recorded in results.json)."""
    cfg = copy.deepcopy(cfg)
    tc = cfg["train"]
    if "epochs" in tc:
        raise ValueError("configs must use train.total_steps, not epochs")
    if steps is not None:
        tc["total_steps"] = int(steps)
    if warmup is not None:
        tc["warmup_iters"] = int(warmup)
    total, warm = int(tc["total_steps"]), int(tc["warmup_iters"])
    val_every, ckpt_every = int(tc.get("val_every", 1000)), int(tc.get("ckpt_every", 3000))
    seed = cfg.get("seed", 42)
    set_seed(seed)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(tc.get("amp", True)) and device.type == "cuda"
    name = cfg["name"] + (f"_overfit{overfit}" if overfit else "")
    run_dir = os.path.join(out_dir, name)
    os.makedirs(run_dir, exist_ok=True)

    if overfit:
        loader, train_ds = build_overfit_loader(cfg, overfit)
        val_loader = build_val_loader(cfg, train_ds)     # overfit: "val" = the same images
    else:
        loader, train_ds = build_train_loader(cfg)
        val_loader = build_val_loader(cfg)

    model = RoadDamageDetector(cfg).to(device).train()
    crit = FCOSLoss(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=float(tc["lr"]), momentum=float(tc["momentum"]),
                          weight_decay=float(tc["weight_decay"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warm, total))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    clip = tc.get("grad_clip")

    sha, dirty = git_commit()
    results = {"name": name, "seed": seed, "git_commit": sha, "git_dirty": dirty,
               "config": cfg, "overfit": overfit, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "torch": torch.__version__, "amp": amp, "total_steps": total,
               "train_images": len(train_ds), "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def write_results():
        with open(os.path.join(run_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)

    write_results()                                      # a crashed run still says what it was
    print(f"{name}: {total} steps on {device} (amp={amp}), {len(train_ds)} train images, "
          f"{len(loader)} batches/epoch, commit {sha[:8] if sha else '?'}{' (dirty)' if dirty else ''}")

    t0 = time.time()
    val = {}
    recent = []
    epoch = 0
    with open(os.path.join(run_dir, "log.csv"), "w", newline="") as fcsv:
        log = csv.DictWriter(fcsv, fieldnames=LOG_FIELDS)
        log.writeheader()
        for step, (epoch, (x, targets)) in enumerate(step_batches(loader, total), start=1):
            x = x.to(device, non_blocking=True)
            lr = opt.param_groups[0]["lr"]
            with torch.autocast(device.type, enabled=amp):
                out = model(x)
            r = crit(out, targets)
            loss_val = r["loss"].detach().item()
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"loss is {loss_val} at step {step}; stopping")
            opt.zero_grad(set_to_none=True)
            scaler.scale(r["loss"]).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(params, float(clip) if clip else float("inf"))
            scaler.step(opt)
            scaler.update()
            sched.step()

            row = {"step": step, "epoch": epoch, "lr": f"{lr:.6g}",
                   "loss": f"{loss_val:.5f}", "cls": f"{float(r['cls']):.5f}",
                   "box": f"{float(r['box']):.5f}", "ctr": f"{float(r['ctr']):.5f}",
                   "num_pos": r["num_pos"], "grad_norm": f"{float(gnorm):.4f}",
                   "seconds": f"{time.time() - t0:.1f}"}
            recent = (recent + [loss_val])[-log_every:]
            if step % val_every == 0 or step == total:
                val = validation_loss(model, crit, val_loader, device, amp)
                row.update({f"val_{k}": f"{v:.5f}" for k, v in val.items()})
                print(f"  step {step}: val loss {val['loss']:.4f} (cls {val['cls']:.4f} "
                      f"box {val['box']:.4f} ctr {val['ctr']:.4f})")
            log.writerow(row)
            if step % log_every == 0 or step == total:
                fcsv.flush()
                print(f"step {step:>6}/{total}  epoch {epoch}  lr {lr:.5f}  "
                      f"loss {np.mean(recent):.4f}  ({time.time() - t0:.0f}s)")
            if step % ckpt_every == 0:
                save_checkpoint(os.path.join(run_dir, f"step_{step}.pt"),
                                model, opt, scaler, sched, step, cfg)

    save_checkpoint(os.path.join(run_dir, "last.pt"), model, opt, scaler, sched, total, cfg)
    results.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "train_seconds": round(time.time() - t0, 1), "epochs_started": epoch + 1,
                    f"final_train_loss_mean_last_{len(recent)}": float(np.mean(recent)),
                    "final_val": val})
    write_results()
    plot_log(os.path.join(run_dir, "log.csv"), os.path.join(run_dir, "loss_curve.png"),
             title=f"{name}: training loss")
    if overfit:
        draw_prediction(model, train_ds, most_boxes(train_ds), device,
                        os.path.join(run_dir, "overfit_pred.png"))
    print(f"done: {run_dir}")
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--overfit", type=int, default=None, metavar="N",
                    help="train on the first N training images, no augmentation (debug)")
    ap.add_argument("--steps", type=int, default=None, help="override train.total_steps (debug)")
    ap.add_argument("--warmup", type=int, default=None, help="override train.warmup_iters (debug)")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    a = ap.parse_args(argv)
    if (a.steps is not None or a.warmup is not None) and not a.overfit:
        print("WARNING: --steps/--warmup change the schedule; real runs must all use the config's "
              "total_steps. The override is recorded in results.json.", file=sys.stderr)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, overfit=a.overfit, steps=a.steps, warmup=a.warmup, out_dir=a.out_dir, device=a.device)


if __name__ == "__main__":
    main()
