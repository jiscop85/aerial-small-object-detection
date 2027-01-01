"""Whole-image and tiled inference with this project's own merging."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms, box_iou


def tile_origins(length, tile, overlap):
    if length <= tile:
        return [0]
    step = int(tile * (1 - overlap))
    starts = list(range(0, length - tile, step))
    return starts + [length - tile]


def make_views(height, width, tile, overlap):
    """Crops (x1,y1,x2,y2): the whole image, then overlapping tiles."""
    views = [(0, 0, width, height)]
    if tile:
        views += [(x, y, min(x + tile, width), min(y + tile, height))
                  for y in tile_origins(height, tile, overlap)
                  for x in tile_origins(width, tile, overlap)]
    return views


def cut_by_tile(boxes, view, width, height, margin=2.0):
    """Boxes touching a tile border that is not an image border."""
    x1, y1, x2, y2 = view
    return (((boxes[:, 0] <= x1 + margin) & (x1 > 0))
            | ((boxes[:, 1] <= y1 + margin) & (y1 > 0))
            | ((boxes[:, 2] >= x2 - margin) & (x2 < width))
            | ((boxes[:, 3] >= y2 - margin) & (y2 < height)))


def merge(boxes, scores, labels, iou=0.6, fuse=False, limit=500):
    """Class-wise NMS; with `fuse`, each kept box is the score-weighted average
    of the boxes it suppressed."""
    keep = batched_nms(boxes, scores, labels, iou)[:limit]
    out = boxes[keep]
    if fuse and len(keep):
        overlap = box_iou(out, boxes) * (labels[keep][:, None] == labels[None])
        weight = (overlap > max(iou, 0.55)) * scores[None]
        out = weight @ boxes / weight.sum(1, keepdim=True).clamp(min=1e-9)
    return out, scores[keep], labels[keep]


@torch.inference_mode()
def run_views(model, image, views, size, device, conf):
    """image: uint8 tensor (3,H,W). Each view is resized so its long side is `size`."""
    batches = {}
    for view in views:
        x1, y1, x2, y2 = view
        crop = image[:, y1:y2, x1:x2][None].float() / 255
        ratio = size / max(crop.shape[-2:])
        new = [max(1, round(d * ratio)) for d in crop.shape[-2:]]
        crop = F.interpolate(crop, new, mode="bilinear", align_corners=False)
        pad = [(32 - d % 32) % 32 for d in new]
        crop = F.pad(crop, (0, pad[1], 0, pad[0]), value=114 / 255)
        batches.setdefault(crop.shape[-2:], []).append((view, crop, new))
    for group in batches.values():
        stacked = torch.cat([c for _, c, _ in group]).to(device)
        output = model(stacked)
        output = output[0] if isinstance(output, (list, tuple)) else output
        for (view, _, new), pred in zip(group, output):
            cls_score, cls = pred[4:4 + 10].max(0)  # the 10 benchmark classes
            keep = cls_score > conf
            cx, cy, w, h = pred[:4, keep]
            x1, y1, x2, y2 = view
            sx, sy = (x2 - x1) / new[1], (y2 - y1) / new[0]
            boxes = torch.stack([(cx - w / 2) * sx + x1, (cy - h / 2) * sy + y1,
                                 (cx + w / 2) * sx + x1, (cy + h / 2) * sy + y1], 1)
            boxes[:, 0::2] = boxes[:, 0::2].clamp(x1, x2)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(y1, y2)
            yield view, boxes, cls_score[keep], cls[keep]


def detect(model, image, config, device, conf=0.001):
    height, width = image.shape[1:]
    views = make_views(height, width, config.get("tile", 0), config.get("overlap", 0.2))
    boxes, scores, labels = [], [], []
    for view, b, s, c in run_views(model, image, views, config["size"], device, conf):
        # Pre-suppress per view so that one view cannot flood the merge.
        k = batched_nms(b, s, c, 0.7)[:500]
        b, s, c = b[k], s[k], c[k]
        s = torch.where(cut_by_tile(b, view, width, height),
                        s * config.get("edge_weight", 1.0), s)
        boxes.append(b)
        scores.append(s)
        labels.append(c)
    out = merge(torch.cat(boxes), torch.cat(scores), torch.cat(labels),
                config.get("iou", 0.6), config.get("fuse", False))
    return tuple(t.cpu().numpy() for t in out)
