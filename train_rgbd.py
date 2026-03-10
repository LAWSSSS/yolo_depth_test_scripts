"""阶段3A: 训练 RGBD 4 通道 YOLOv8n-seg。

利用 Ultralytics 8.3.169 原生多通道支持:
  - data_rgbd.yaml 中 channels: 4 自动传给 model 和 dataset
  - .npy 文件自动被 load_image 优先加载
  - 首层 Conv 权重自动从 3ch 扩展到 4ch (第 4 通道零初始化)

额外 patch: RandomHSV 只对前 3 通道 (BGR) 做 HSV 增强, 第 4 通道 (depth) 保持不变。

用法:
    python scripts/train_rgbd.py [--device 7] [--imgsz 1280] [--batch 16] [--epochs 100]
"""

import argparse
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.data.augment import RandomHSV


def _hsv_call_4ch(self, labels: Dict[str, Any]) -> Dict[str, Any]:
    """RandomHSV patch: 对 4+ 通道图像, 仅对前 3 通道做 HSV, 其余通道保持不变."""
    img = labels["img"]
    n_ch = img.shape[-1] if img.ndim == 3 else 1

    if n_ch < 3:
        return labels

    if self.hgain or self.sgain or self.vgain:
        dtype = img.dtype
        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain]
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x + r[0] * 180) % 180).astype(dtype)
        lut_sat = np.clip(x * (r[1] + 1), 0, 255).astype(dtype)
        lut_val = np.clip(x * (r[2] + 1), 0, 255).astype(dtype)
        lut_sat[0] = 0

        bgr = np.ascontiguousarray(img[:, :, :3])
        hue, sat, val = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
        im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=bgr)
        img[:, :, :3] = bgr

    return labels


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "datasets" / "steel_thickness" / "data_rgbd.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RGBD 4ch YOLO-seg")
    parser.add_argument("--device", default="7")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    RandomHSV.__call__ = _hsv_call_4ch

    pt_path = PROJECT_ROOT / "pretrained_model" / "yolov8n-seg.pt"
    if not pt_path.exists():
        pt_path = Path("yolov8n-seg.pt")
    model = YOLO(str(pt_path))

    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(PROJECT_ROOT / "runs" / "segment"),
        name="rgbd_4ch",
        exist_ok=True,
        patience=30,
        save=True,
        plots=True,
        val=True,
        workers=4,
    )


if __name__ == "__main__":
    main()
