"""Average precision (COCO style) with ignore regions and a small-object score."""
import numpy as np

IOUS = np.arange(0.5, 0.96, 0.05)
SMALL_AREA = 32**2


def intersection(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.prod(np.clip(rb - lt, 0, None), axis=2)


def area(boxes):
    return np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)


def match_image(det, scores, det_labels, gt, gt_labels, ignore, small_only):
    """Per detection: true positive at each IoU (D,T), and whether it counts (D,T)."""
    order = np.argsort(-scores, kind="stable")
    det, det_labels = det[order], det_labels[order]
    tp = np.zeros((len(det), len(IOUS)), bool)
    keep = np.ones_like(tp)
    inter = intersection(det, gt)
    iou = inter / np.maximum(area(det)[:, None] + area(gt)[None] - inter, 1e-9)
    iou[det_labels[:, None] != gt_labels[None]] = 0
    gt_ignored = area(gt) >= SMALL_AREA if small_only else np.zeros(len(gt), bool)
    in_ignore = np.zeros(len(det), bool)
    if len(ignore):
        in_ignore = intersection(det, ignore).max(1) > 0.5 * area(det)
    outside_range = (area(det) >= SMALL_AREA) if small_only else np.zeros(len(det), bool)
    for t, threshold in enumerate(IOUS):
        taken = np.zeros(len(gt), bool)
        for d in range(len(det)):
            best, found = threshold, -1
            if len(gt):
                candidates = np.where(~taken & (iou[d] >= threshold))[0]
                # Prefer a counted ground truth over an ignored one.
                counted = candidates[~gt_ignored[candidates]]
                candidates = counted if len(counted) else candidates
                if len(candidates):
                    found = candidates[np.argmax(iou[d, candidates])]
                    best = iou[d, found]
            if found >= 0:
                taken[found] = True
                tp[d, t] = not gt_ignored[found]
                keep[d, t] = not gt_ignored[found]
            elif in_ignore[d] or outside_range[d]:
                keep[d, t] = False
    return order, tp, keep


def evaluate(predictions, truths, num_classes):
    """predictions: [(boxes, scores, labels)], truths: [(boxes, labels, ignore)]."""
    out = {}
    for suffix, small_only in (("", False), ("_small", True)):
        scores, labels, tps, keeps = [], [], [], []
        totals = np.zeros(num_classes)
        for (det, s, dl), (gt, gl, ignore) in zip(predictions, truths):
            counted = area(gt) < SMALL_AREA if small_only else np.ones(len(gt), bool)
            totals += np.bincount(gl[counted], minlength=num_classes)
            order, tp, keep = match_image(det, s, dl, gt, gl, ignore, small_only)
            scores.append(s[order])
            labels.append(dl[order])
            tps.append(tp)
            keeps.append(keep)
        scores, labels = np.concatenate(scores), np.concatenate(labels)
        tps, keeps = np.concatenate(tps), np.concatenate(keeps)
        ap = np.full((num_classes, len(IOUS)), np.nan)
        for c in np.flatnonzero(totals):
            index = np.flatnonzero(labels == c)
            index = index[np.argsort(-scores[index], kind="stable")]
            for t in range(len(IOUS)):
                hits = tps[index, t][keeps[index, t]]
                recall = np.cumsum(hits) / totals[c]
                precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
                precision = np.maximum.accumulate(precision[::-1])[::-1]
                points = np.searchsorted(recall, np.linspace(0, 1, 101))
                ap[c, t] = np.append(precision, 0)[points].mean()
        out["ap50" + suffix] = float(np.nanmean(ap[:, 0]))
        out["ap" + suffix] = float(np.nanmean(ap))
    return out
