# Small object detection in aerial images

[![CI](https://github.com/jiscop85/aerial-small-object-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/aerial-small-object-detection/actions/workflows/ci.yml)

Getting more small objects out of drone imagery
([VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset)) at inference
time: tiled inference, a merge step that handles objects cut by tile borders,
an own COCO-style evaluator with ignore regions, and ONNX export with a
parity check.

**The detector weights are not mine:** this uses the published YOLOv8s
checkpoint [dronefreak/visdrone-yolov8s](https://huggingface.co/dronefreak/visdrone-yolov8s)
(AGPL-3.0). `notebooks/train_colab.ipynb` trains an own model on a free Colab
GPU; no result from it is reported here yet.

![Detections](results/example.jpg)

## Results on test-dev (1610 images)

| Setting | AP50 | AP50-95 | AP small | ms / image |
|---|---:|---:|---:|---:|
| full 1280 | 0.417 | 0.247 | 0.144 | 15 |
| full 1920 | 0.437 | 0.257 | 0.172 | 23 |
| tiled 640 -> 960, edge + fusion (chosen on val) | 0.455 | 0.272 | 0.178 | 97 |

Against running the checkpoint at its training size, the chosen setting raises
AP50 from 0.417 to 0.455 and small-object AP from 0.144 to 0.178,
at 6.4 times the time per image. One larger pass
(`full 1920`) gets much of the small-object gain far more cheaply.

## All settings on val (548 images, used for choosing)

| Setting | AP50 | AP50-95 | AP small | ms / image |
|---|---:|---:|---:|---:|
| full 640 | 0.336 | 0.197 | 0.099 | 9 |
| full 1280 | 0.531 | 0.326 | 0.238 | 16 |
| full 1920 | 0.546 | 0.335 | 0.262 | 24 |
| tiled 640 -> 640 | 0.497 | 0.305 | 0.218 | 46 |
| tiled 640 -> 960 | 0.548 | 0.336 | 0.263 | 101 |
| tiled 800 -> 1280 | 0.566 | 0.348 | 0.273 | 57 |
| tiled 640 -> 960, edge down-weighted | 0.565 | 0.350 | 0.272 | 83 |
| tiled 640 -> 960, edge + fusion | 0.566 | 0.352 | 0.275 | 82 |

![Speed and accuracy](results/speed_accuracy.png)

Times: NVIDIA GeForce RTX 4070 Laptop GPU, PyTorch, detection and merging only (no image decoding).
"Small" means objects under 32 x 32 pixels. "A -> B" crops A-pixel tiles and
resizes each to B pixels; the whole image is always processed as well.

## ONNX

Export size 44.6 MB. Largest difference from PyTorch on a test input:
0.0021 px (boxes), 1.4e-07 (scores).
ONNX Runtime on CPU: 39 ms for one 640 x 640 pass.

## Reproduce

Needs Python 3.10+ and a PyTorch install (a GPU is strongly recommended).

```bash
pip install -e ".[run]"
python -m aerialdet
```

The first run downloads the evaluation images (about 390 MB) and the
checkpoint. Tests: `pip install -e ".[dev]" && pytest`.

## Limitations

- The evaluator follows COCO-style AP; it is not the official VisDrone toolkit,
  so numbers are not directly comparable with leaderboards.
- Tiled inference is not real time here; the single pass is.
- Timings are from one laptop GPU. No video stream, TensorRT or edge device was tested.

## Licences

Code: AGPL-3.0 (it builds on Ultralytics). VisDrone is for research and
non-commercial use and is not included here.
