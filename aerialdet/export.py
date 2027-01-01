"""ONNX export, checked against PyTorch and timed with ONNX Runtime on CPU."""
import copy
import time
from pathlib import Path

import numpy as np
import torch


def export_and_check(model, items, out, report, size=640):
    import onnxruntime as ort
    net = copy.deepcopy(model).cpu().float().eval()
    for module in net.modules():
        if hasattr(module, "export"):
            module.export, module.format, module.dynamic = True, "onnx", True
    path = Path("weights") / "visdrone-yolov8s.onnx"
    path.parent.mkdir(exist_ok=True)
    example = torch.zeros(1, 3, size, size)
    net(example)
    torch.onnx.export(net, example, str(path), opset_version=17, dynamo=False,
                      input_names=["images"], output_names=["predictions"],
                      dynamic_axes={"images": {0: "batch", 2: "h", 3: "w"},
                                    "predictions": {0: "batch", 2: "anchors"}})
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    sample = torch.rand(1, 3, size, size)
    with torch.inference_mode():
        expected = net(sample).numpy()
    got = session.run(None, {"images": sample.numpy()})[0]
    times = []
    for _ in range(20):
        start = time.perf_counter()
        session.run(None, {"images": sample.numpy()})
        times.append(time.perf_counter() - start)
    report["onnx"] = {
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "max_abs_difference_boxes_px": float(np.abs(got - expected)[:, :4].max()),
        "max_abs_difference_scores": float(np.abs(got - expected)[:, 4:].max()),
        "cpu_ms_640": float(np.median(times) * 1000),
    }
