"""VisDrone-DET annotations: boxes as x1,y1,x2,y2 and ignore regions."""
from pathlib import Path

import numpy as np

CLASSES = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
           "awning-tricycle", "bus", "motor")


def parse_annotation(text):
    """Returns boxes (N,4), class ids (N,), ignore regions (M,4)."""
    boxes, labels, ignore = [], [], []
    for line in text.split():
        x, y, w, h, score, category = map(int, line.strip(",").split(",")[:6])
        box = (x, y, x + w, y + h)
        if score == 0 or not 1 <= category <= len(CLASSES):
            ignore.append(box)
        elif w > 0 and h > 0:
            boxes.append(box)
            labels.append(category - 1)
    return (np.array(boxes, float).reshape(-1, 4), np.array(labels, int),
            np.array(ignore, float).reshape(-1, 4))


def split(root, name):
    """[(image path, boxes, labels, ignore)] for 'val' or 'test-dev'."""
    folder = Path(root) / f"VisDrone2019-DET-{name}"
    return [(p, *parse_annotation((folder / "annotations" / f"{p.stem}.txt").read_text()))
            for p in sorted((folder / "images").glob("*.jpg"))]
