import numpy as np
import pytest

from aerialdet.data import parse_annotation
from aerialdet.metrics import evaluate

GT = np.array([[0, 0, 20, 20], [100, 100, 200, 200]], float)
NONE = np.zeros((0, 4))


def test_annotation_ignore_regions():
    boxes, labels, ignore = parse_annotation("1,2,3,4,1,4,0,0\n5,5,9,9,0,0,0,0,\n")
    assert boxes.tolist() == [[1, 2, 4, 6]] and labels.tolist() == [3]
    assert ignore.tolist() == [[5, 5, 14, 14]]


def test_perfect_predictions_score_one():
    pred = (GT, np.array([0.9, 0.8]), np.array([0, 0]))
    out = evaluate([pred], [(GT, np.array([0, 0]), NONE)], 1)
    assert out["ap"] == out["ap_small"] == pytest.approx(1.0)


def test_detection_in_ignore_region_is_not_a_false_positive():
    det = np.vstack([[300, 300, 320, 320], GT])
    pred = (det, np.array([0.99, 0.9, 0.8]), np.zeros(3, int))
    truth = (GT, np.array([0, 0]), np.array([[290, 290, 330, 330]], float))
    assert evaluate([pred], [truth], 1)["ap"] == pytest.approx(1.0)
    assert evaluate([pred], [(GT, np.array([0, 0]), NONE)], 1)["ap"] < 0.9


def test_tiles_cover_the_image():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from aerialdet.infer import make_views, merge

    covered = np.zeros((1078, 1916), bool)
    for x1, y1, x2, y2 in make_views(1078, 1916, 640, 0.2)[1:]:
        covered[y1:y2, x1:x2] = True
    assert covered.all()
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]])
    out, scores, _ = merge(boxes, torch.tensor([0.9, 0.5, 0.4]),
                           torch.zeros(3, dtype=torch.long), iou=0.5, fuse=True)
    assert len(out) == 2 and 0 < out[0, 0] < 1
