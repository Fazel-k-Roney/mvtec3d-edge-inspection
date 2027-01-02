"""RGB branch end-to-end on one category: memory bank, test scores, heatmaps and AUROC."""

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from inspect3d.data import load_sample
from inspect3d.features_rgb import MODEL_ID, RGBFeatureExtractor
from inspect3d.patchcore import PatchCore


def to_pixel_map(patch_scores: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Upsample a (g, g) patch score map to image size and smooth it (sigma = 4)."""
    x = torch.from_numpy(patch_scores)[None, None]
    up = F.interpolate(x, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
    return gaussian_filter(up, sigma=4).astype(np.float32)


def main(category: str, coreset_ratio: float = 0.1) -> None:
    root = Path("data/mvtec3d") / category
    extractor = RGBFeatureExtractor()

    t0 = time.time()
    train = sorted((root / "train/good/rgb").glob("*.png"))
    feats = [extractor(load_sample(p).rgb) for p in train]
    t_feat = time.time() - t0
    print(f"train features: {len(feats)} images in {t_feat:.0f} s")

    t0 = time.time()
    model = PatchCore(coreset_ratio)
    model.fit(feats)
    t_bank = time.time() - t0
    print(f"memory bank: {model.bank.shape} in {t_bank:.0f} s")
    Path("models").mkdir(exist_ok=True)
    model.save(f"models/{category}_rgb_bank.npy")

    labels, img_scores, pix_scores, pix_gt, examples = [], [], [], [], []
    for p in sorted((root / "test").glob("*/rgb/*.png")):
        s = load_sample(p)
        amap = to_pixel_map(model.score(extractor(s.rgb)), s.rgb.shape[:2])
        labels.append(int(s.label != "good"))
        img_scores.append(float(amap.max()))
        pix_scores.append(amap.ravel())
        pix_gt.append(s.mask.ravel())
        if p.stem == "000":
            examples.append((s, amap))

    i_auroc = roc_auc_score(labels, img_scores)
    p_auroc = roc_auc_score(np.concatenate(pix_gt), np.concatenate(pix_scores))
    print(f"I-AUROC = {i_auroc:.3f}   P-AUROC = {p_auroc:.3f}   ({len(labels)} test images)")

    metrics = {
        "category": category,
        "branch": "rgb",
        "backbone": MODEL_ID,
        "image_size": 448,
        "coreset_ratio": coreset_ratio,
        "bank_size": int(model.bank.shape[0]),
        "n_train": len(train),
        "n_test": len(labels),
        "i_auroc": round(i_auroc, 4),
        "p_auroc": round(p_auroc, 4),
        "seconds_train_features": round(t_feat, 1),
        "seconds_coreset": round(t_bank, 1),
    }
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    out_json = Path(f"results/metrics/{category}_rgb.json")
    out_json.write_text(json.dumps(metrics, indent=2))
    print("saved", out_json)

    vmax = max(a.max() for _, a in examples)
    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.3 * len(examples)))
    for row, (s, amap) in zip(axes, examples):
        row[0].imshow(s.rgb)
        row[0].set_title(s.label)
        row[1].imshow(s.rgb)
        row[1].imshow(amap, cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        row[1].set_title(f"heatmap (max {amap.max():.2f})")
        row[2].imshow(s.mask, cmap="gray")
        row[2].set_title("ground truth")
        for ax in row:
            ax.axis("off")
    out_png = Path(f"results/figures/{category}_rgb_heatmaps.png")
    fig.savefig(out_png, dpi=90, bbox_inches="tight")
    print("saved", out_png)


if __name__ == "__main__":
    main(sys.argv[1])
