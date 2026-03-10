"""阶段2.2: 用 best.pt 在 val 集上推理, 保存逐实例预测结果供后处理。

输出:
    outputs/baseline_comparison/val_predictions.json
    每条记录: {image, instance_id, class_pred, conf, mask_polygon, bbox}

用法:
    python scripts/val_inference.py [--device 0]
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BEST_PT = PROJECT_ROOT / "runs" / "segment" / "baseline_rgb" / "weights" / "best.pt"
VAL_IMAGES = PROJECT_ROOT / "datasets" / "steel_thickness" / "val" / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline_comparison"
CLASS_NAMES = ["0-1mm", "1-2mm", "2-3mm", "3-4mm", "4-5mm", "gt5mm", "unknown"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not BEST_PT.exists():
        raise FileNotFoundError(f"best.pt not found: {BEST_PT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(BEST_PT))

    img_paths = sorted(VAL_IMAGES.glob("*.jpg"))
    log.info("Val images: %d", len(img_paths))

    all_preds: list[dict] = []

    for img_path in img_paths:
        results = model.predict(
            source=str(img_path),
            device=args.device,
            imgsz=args.imgsz,
            conf=0.25,
            iou=0.7,
            save=False,
            verbose=False,
        )
        r = results[0]

        if r.masks is None or len(r.masks) == 0:
            log.warning("No detections: %s", img_path.name)
            continue

        boxes = r.boxes
        masks = r.masks

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            bbox = boxes.xyxy[i].cpu().numpy().tolist()

            mask_xy = masks.xy[i]
            poly = [[float(x), float(y)] for x, y in mask_xy]

            all_preds.append({
                "image": img_path.name,
                "instance_id": f"{img_path.stem}_{i}",
                "class_pred": cls_id,
                "class_name": CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "?",
                "conf": round(conf, 4),
                "bbox": [round(v, 1) for v in bbox],
                "mask_polygon": poly,
            })

    out_path = OUTPUT_DIR / "val_predictions.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_preds, f, ensure_ascii=False, indent=2)

    log.info("Saved %d instances from %d images -> %s", len(all_preds), len(img_paths), out_path)

    cls_counts = {}
    for p in all_preds:
        cn = p["class_name"]
        cls_counts[cn] = cls_counts.get(cn, 0) + 1
    log.info("Class distribution: %s", cls_counts)


if __name__ == "__main__":
    main()
