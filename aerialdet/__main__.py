"""`python -m aerialdet`: tune inference on val, report on test-dev, export ONNX."""
import argparse
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, split
from .infer import detect
from .metrics import evaluate

ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
WEIGHTS = "https://huggingface.co/dronefreak/visdrone-yolov8s/resolve/main/best.pt"

CONFIGS = {
    "full 640": dict(size=640),
    "full 1280": dict(size=1280),  # the size the checkpoint was trained at
    "full 1920": dict(size=1920),
    "tiled 640 -> 640": dict(size=640, tile=640),
    "tiled 640 -> 960": dict(size=960, tile=640),
    "tiled 800 -> 1280": dict(size=1280, tile=800),
    "tiled 640 -> 960, edge down-weighted": dict(size=960, tile=640, edge_weight=0.5),
    "tiled 640 -> 960, edge + fusion": dict(size=960, tile=640, edge_weight=0.5, fuse=True),
}
BASELINE = "full 1280"


def download(data, weights):
    for name in ("val", "test-dev"):
        folder = data / f"VisDrone2019-DET-{name}"
        if not folder.exists():
            archive = data / f"{folder.name}.zip"
            if not archive.exists():
                data.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(ASSETS + archive.name, archive)
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(data)
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS, weights)


def load_model(weights, device):
    from ultralytics import YOLO  # only needed to read the checkpoint
    model = YOLO(str(weights)).model.to(device).float().eval()
    names = [model.names[i] for i in range(len(model.names))]
    # The checkpoint has one extra class, "others", which the benchmark ignores.
    if tuple(names[:len(CLASSES)]) != CLASSES:
        raise SystemExit(f"unexpected classes: {names}")
    return model


def read_image(path, device):
    import cv2
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).to(device)


def run(model, items, config, device):
    predictions, seconds = [], []
    for path, *_ in items:
        image = read_image(path, device)
        start = time.perf_counter()
        predictions.append(detect(model, image, config, device))
        if device == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    result = evaluate(predictions, [i[1:] for i in items], len(CLASSES))
    result["ms_per_image"] = float(np.median(seconds[5:] or seconds) * 1000)
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="weights/visdrone-yolov8s.pt")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--limit", type=int, help="only the first N images (smoke test)")
    args = parser.parse_args()
    data, weights, out = Path(args.data), Path(args.weights), Path(args.out)
    out.mkdir(exist_ok=True)
    download(data, weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights, device)

    val = split(data, "val")[:args.limit]
    report = {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
              "val": {}, "test": {}}
    for name, config in CONFIGS.items():
        report["val"][name], _ = run(model, val, config, device)
        print(name, report["val"][name], flush=True)
    chosen = max(CONFIGS, key=lambda n: report["val"][n]["ap"])
    report["chosen"] = chosen

    # test-dev is used once, for the baseline, the best single pass and the choice.
    single = max((n for n in CONFIGS if n.startswith("full")),
                 key=lambda n: report["val"][n]["ap"])
    test = split(data, "test-dev")[:args.limit]
    for name in dict.fromkeys([BASELINE, single, chosen]):
        report["test"][name], predictions = run(model, test, CONFIGS[name], device)
        print("test", name, report["test"][name], flush=True)
    report["images"] = {"val": len(val), "test": len(test)}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    from .export import export_and_check
    export_and_check(model, val, out, report)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    from .figures import draw
    draw(model, test, CONFIGS, chosen, report, device, out)


if __name__ == "__main__":
    main()
