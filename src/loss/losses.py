"""Training losses.  (OWNER: loss role)  -- OURS; uses torchvision.ops loss utilities (allowed)

FCOSLoss(cfg)(out, targets) -> {"loss", "cls", "box", "ctr", "num_pos"}
    out     : RoadDamageDetector.forward() output (per-level "cls", "reg", "ctr", "points", "strides")
    targets : list of dataset target dicts ("boxes" xyxy in resized-image pixels, "labels")

Targets come from targets.assign_targets (incl. the nearest-cell fallback); predictions are
flattened with targets.concat_levels so both use the same cell order.

    cls : sigmoid focal loss over ALL cells (positives and background), one-hot targets,
          alpha / gamma from cfg["loss"]
    box : GIoU loss on POSITIVE cells only. The ltrb distances (predicted and target) are turned
          into boxes around the same cell centre, so only their difference matters.
    ctr : BCE-with-logits on POSITIVE cells only, target = FCOS centerness of the target ltrb
          sqrt( min(l,r)/max(l,r) * min(t,b)/max(t,b) )
Each term is summed, then divided by the number of positive cells in the whole batch, clamped to
at least 1 so a batch of only empty images does not divide by zero (its box and ctr terms are 0
and its cls term is the plain sum over background cells). loss = cls + box + ctr (equal weights,
as in FCOS). All maths is done in float32, so it is safe under AMP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

from .targets import assign_targets, concat_levels


def centerness_target(reg):
    """reg [K, 4] ltrb (all > 0) -> [K] in (0, 1]; 1 at the box centre, -> 0 near an edge."""
    lr, tb = reg[:, [0, 2]], reg[:, [1, 3]]
    c = (lr.min(1).values / lr.max(1).values) * (tb.min(1).values / tb.max(1).values)
    return c.clamp(min=0).sqrt()


def ltrb_to_boxes(points, reg):
    """points [K, 2], reg [K, 4] ltrb -> boxes [K, 4] xyxy."""
    return torch.cat([points - reg[:, :2], points + reg[:, 2:]], dim=1)


class FCOSLoss(nn.Module):
    def __init__(self, cfg, num_classes=4):
        super().__init__()
        lc = cfg["loss"]
        if lc.get("box_loss", "giou") != "giou":
            raise ValueError(f"box_loss {lc['box_loss']!r} not supported (only 'giou')")
        self.alpha = float(lc.get("focal_alpha", 0.25))
        self.gamma = float(lc.get("focal_gamma", 2.0))
        self.num_classes = num_classes

    def forward(self, out, targets):
        t = assign_targets(out["points"], out["strides"], targets, self.num_classes)
        cls = concat_levels(out["cls"]).float()                        # [B, N, C]
        reg = concat_levels(out["reg"]).float()                        # [B, N, 4]
        ctr = concat_levels(out["ctr"]).float().squeeze(-1)            # [B, N]
        pos = t["pos"]                                                 # [B, N]
        num_pos = int(pos.sum())
        norm = max(num_pos, 1)

        onehot = F.one_hot(t["labels"], self.num_classes + 1)[..., :self.num_classes].float()
        loss_cls = sigmoid_focal_loss(cls, onehot, self.alpha, self.gamma, reduction="sum") / norm

        pts = torch.cat(out["points"], 0).float()[None].expand(pos.shape[0], -1, -1)[pos]
        reg_t = t["reg"][pos].float()
        loss_box = generalized_box_iou_loss(ltrb_to_boxes(pts, reg[pos]),
                                            ltrb_to_boxes(pts, reg_t), reduction="sum") / norm
        loss_ctr = F.binary_cross_entropy_with_logits(
            ctr[pos], centerness_target(reg_t), reduction="sum") / norm

        return {"loss": loss_cls + loss_box + loss_ctr, "cls": loss_cls.detach(),
                "box": loss_box.detach(), "ctr": loss_ctr.detach(), "num_pos": num_pos}
