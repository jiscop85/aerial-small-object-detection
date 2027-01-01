"""Accuracy/speed chart and one example image."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .infer import detect  # noqa: E402


def draw(model, items, configs, chosen, report, device, out):
    from .__main__ import BASELINE, read_image
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (name, r) in enumerate(report["val"].items()):
        ax.scatter(r["ms_per_image"], r["ap50"], s=40)
        ax.annotate(name, (r["ms_per_image"], r["ap50"]), fontsize=7,
                    xytext=(5, -3 + 6 * (i % 2)), textcoords="offset points")
    ax.set_xlabel(f"milliseconds per image ({report['device']})")
    ax.set_ylabel("AP50 on val")
    ax.margins(x=0.25)
    fig.tight_layout()
    fig.savefig(out / "speed_accuracy.png", dpi=150)
    plt.close(fig)

    # The test image with the most small objects, both methods at conf 0.25.
    def small(item):
        box = item[1]
        return int((np.prod(box[:, 2:] - box[:, :2], axis=1) < 1024).sum())

    item = max(items, key=small)
    image = read_image(item[0], device)
    picture = image.permute(1, 2, 0).cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, name in zip(axes, (BASELINE, chosen)):
        boxes, scores, _ = detect(model, image, configs[name], device, conf=0.25)
        ax.imshow(picture)
        for x1, y1, x2, y2 in boxes:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                       edgecolor="#ff2d55", lw=0.7))
        ax.set_title(f"{name}: {len(boxes)} detections ({len(item[1])} labelled objects)",
                     fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "example.jpg", dpi=130)
    plt.close(fig)
