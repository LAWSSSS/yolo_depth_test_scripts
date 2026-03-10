"""阶段3A: 生成 RGBD 4 通道数据 (RGB + depth_grad)。

对每张 train/val 图像:
  1. 加载 RGB (H,W,3) uint8
  2. 加载 depth_grad .npy (H,W) float32
  3. depth_grad 归一化: clip(0, p99.5) → [0,255] uint8
  4. 拼接为 (H,W,4) uint8 npy

同时创建 symlink 和 data_rgbd.yaml。

用法:
    python scripts/prepare_rgbd_data.py
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "steel_thickness"
DEPTH_DIR = DATASET_DIR / "depth_grad_small"

SPLITS = {
    "train": DATASET_DIR / "train",
    "val": DATASET_DIR / "val",
}
RGBD_SPLITS = {
    "train": DATASET_DIR / "train_rgbd",
    "val": DATASET_DIR / "val_rgbd",
}


def compute_global_percentile(depth_dir: Path, percentile: float = 99.5) -> float:
    """扫描所有 depth_grad npy, 计算全局 percentile 用于 clip."""
    all_vals: list[float] = []
    for npy_path in sorted(depth_dir.glob("*.npy")):
        grad = np.load(str(npy_path))
        sampled = grad.ravel()[::100]
        all_vals.append(sampled)
    combined = np.concatenate(all_vals)
    pval = float(np.percentile(combined, percentile))
    log.info(
        "Global depth_grad stats (sampled): min=%.4f, max=%.4f, mean=%.4f, p%.1f=%.4f",
        combined.min(), combined.max(), combined.mean(), percentile, pval,
    )
    return pval


def normalize_depth(grad: np.ndarray, clip_val: float) -> np.ndarray:
    """将 float32 depth_grad 归一化到 [0, 255] uint8."""
    normed = np.clip(grad, 0, clip_val) / clip_val * 255.0
    return normed.astype(np.uint8)


def main() -> None:
    log.info("Computing global depth_grad percentile...")
    clip_val = compute_global_percentile(DEPTH_DIR, percentile=99.5)
    log.info("Clip value (p99.5): %.6f", clip_val)

    for split_name, src_dir in SPLITS.items():
        rgbd_dir = RGBD_SPLITS[split_name]
        rgbd_images = rgbd_dir / "images"
        rgbd_labels = rgbd_dir / "labels"

        rgbd_images.mkdir(parents=True, exist_ok=True)

        labels_target = src_dir / "labels"
        if rgbd_labels.is_symlink():
            rgbd_labels.unlink()
        if not rgbd_labels.exists():
            rgbd_labels.symlink_to(labels_target)
            log.info("Symlinked labels: %s -> %s", rgbd_labels, labels_target)

        img_dir = src_dir / "images"
        jpg_files = sorted(img_dir.glob("*.jpg"))
        log.info("[%s] Processing %d images...", split_name, len(jpg_files))

        created, skipped = 0, 0
        for jpg_path in jpg_files:
            stem = jpg_path.stem
            npy_depth = DEPTH_DIR / f"{stem}.npy"

            if not npy_depth.exists():
                log.warning("No depth_grad for %s, skipping", stem)
                skipped += 1
                continue

            jpg_link = rgbd_images / jpg_path.name
            if not jpg_link.exists():
                jpg_link.symlink_to(jpg_path)

            out_npy = rgbd_images / f"{stem}.npy"
            if out_npy.exists():
                created += 1
                continue

            img = cv2.imread(str(jpg_path))
            if img is None:
                log.warning("Failed to read %s", jpg_path)
                skipped += 1
                continue

            grad = np.load(str(npy_depth))

            if grad.shape[:2] != img.shape[:2]:
                grad = cv2.resize(grad, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

            depth_u8 = normalize_depth(grad, clip_val)
            rgbd = np.concatenate([img, depth_u8[:, :, np.newaxis]], axis=2)

            np.save(str(out_npy), rgbd)
            created += 1

        log.info("[%s] Created %d RGBD npy, skipped %d", split_name, created, skipped)

    data_yaml = {
        "path": str(DATASET_DIR),
        "train": "train_rgbd/images",
        "val": "val_rgbd/images",
        "nc": 7,
        "names": ["0-1mm", "1-2mm", "2-3mm", "3-4mm", "4-5mm", "gt5mm", "unknown"],
        "channels": 4,
    }
    yaml_path = DATASET_DIR / "data_rgbd.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)
    log.info("Saved %s", yaml_path)
    log.info("Done.")


if __name__ == "__main__":
    main()
