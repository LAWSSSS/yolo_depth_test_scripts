"""阶段2.1: 训练纯 RGB YOLO-seg baseline (Baseline-A)。

服务器用法:
    cd <project_root>
    python scripts/train_baseline.py [--device 0] [--imgsz 1280] [--batch 16] [--epochs 100]
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "datasets" / "steel_thickness" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO-seg baseline (RGB only)")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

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
        name="baseline_rgb",
        exist_ok=True,
        patience=30,
        save=True,
        plots=True,
        val=True,
        workers=8,
    )


if __name__ == "__main__":
    main()
