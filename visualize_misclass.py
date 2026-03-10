"""可视化被 depth_grad 改变的实例: 绿色=纠正, 红色=恶化。

输出:
    outputs/baseline_comparison/vis_misclass/  每个实例的裁剪图
    outputs/baseline_comparison/misclass_grid.png  汇总大图

用法:
    python scripts/visualize_misclass.py
"""

import json
import logging
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VAL_IMAGES = PROJECT_ROOT / "datasets" / "steel_thickness" / "val" / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline_comparison"
MISCLASS_JSON = OUTPUT_DIR / "misclass_analysis.json"
PRED_JSON = OUTPUT_DIR / "val_predictions.json"
VIS_DIR = OUTPUT_DIR / "vis_misclass"

COLOR_CORRECTED = (0, 200, 0)     # green (BGR)
COLOR_WORSENED = (0, 0, 220)      # red (BGR)
BG_CORRECTED = (200, 255, 200)
BG_WORSENED = (200, 200, 255)
CROP_PAD = 40


def get_pred_by_id(preds: list[dict], instance_id: str) -> dict | None:
    for p in preds:
        if p["instance_id"] == instance_id:
            return p
    return None


def crop_around_bbox(
    img: np.ndarray, bbox: list[float], pad: int = CROP_PAD
) -> tuple[np.ndarray, int, int]:
    h, w = img.shape[:2]
    x1 = max(0, int(bbox[0]) - pad)
    y1 = max(0, int(bbox[1]) - pad)
    x2 = min(w, int(bbox[2]) + pad)
    y2 = min(h, int(bbox[3]) + pad)
    return img[y1:y2, x1:x2].copy(), x1, y1


def draw_instance(
    img: np.ndarray,
    pred: dict,
    mc: dict,
    offset_x: int = 0,
    offset_y: int = 0,
) -> np.ndarray:
    color = COLOR_CORRECTED if mc["changed_by_grad"] == "corrected" else COLOR_WORSENED

    pts = np.array(pred["mask_polygon"], dtype=np.float32)
    pts[:, 0] -= offset_x
    pts[:, 1] -= offset_y
    pts = pts.astype(np.int32)

    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
    cv2.polylines(img, [pts], True, color, 2)

    bbox = pred["bbox"]
    bx1 = int(bbox[0]) - offset_x
    by1 = int(bbox[1]) - offset_y
    bx2 = int(bbox[2]) - offset_x
    by2 = int(bbox[3]) - offset_y
    cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 2)

    tag = "CORRECTED" if mc["changed_by_grad"] == "corrected" else "WORSENED"
    lines = [
        f"[{tag}] conf={mc['conf']:.2f}",
        f"GT: {mc['gt']}",
        f"YOLO: {mc['yolo_pred']}  ->  Hybrid: {mc['hybrid_pred']}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    line_h = 22
    text_y = max(10, by1 - len(lines) * line_h - 5)

    for i, line in enumerate(lines):
        ty = text_y + i * line_h
        (tw, th), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.rectangle(img, (bx1, ty - th - 4), (bx1 + tw + 4, ty + 4), (0, 0, 0), -1)
        cv2.putText(img, line, (bx1 + 2, ty), font, font_scale, (255, 255, 255), thickness)

    return img


def make_grid(cells: list[tuple[np.ndarray, str, str]], max_cols: int = 3) -> np.ndarray:
    """Resize cells to uniform size and arrange in a grid."""
    if not cells:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    cell_w, cell_h = 480, 400
    resized = []
    for img, label, change_type in cells:
        h, w = img.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        r = cv2.resize(img, (new_w, new_h))

        bg_color = BG_CORRECTED if change_type == "corrected" else BG_WORSENED
        canvas = np.full((cell_h, cell_w, 3), bg_color, dtype=np.uint8)
        y0 = (cell_h - new_h) // 2
        x0 = (cell_w - new_w) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = r

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(label, font, 0.45, 1)
        cv2.putText(canvas, label, ((cell_w - tw) // 2, cell_h - 8), font, 0.45, (0, 0, 0), 1)
        resized.append(canvas)

    n_rows = (len(resized) + max_cols - 1) // max_cols
    while len(resized) < n_rows * max_cols:
        resized.append(np.full((cell_h, cell_w, 3), 240, dtype=np.uint8))

    rows = []
    for r in range(n_rows):
        row = np.hstack(resized[r * max_cols : (r + 1) * max_cols])
        rows.append(row)
    grid = np.vstack(rows)

    title_h = 50
    title_bar = np.full((title_h, grid.shape[1], 3), (50, 50, 50), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    corrected = sum(1 for _, _, t in cells if t == "corrected")
    worsened = sum(1 for _, _, t in cells if t == "worsened")
    title = f"Depth Grad Impact: {corrected} corrected (green) / {worsened} worsened (red) / net={corrected - worsened}"
    cv2.putText(title_bar, title, (15, 35), font, 0.7, (255, 255, 255), 2)

    return np.vstack([title_bar, grid])


def main() -> None:
    with open(MISCLASS_JSON, encoding="utf-8") as f:
        misclass = json.load(f)
    with open(PRED_JSON, encoding="utf-8") as f:
        preds = json.load(f)

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Visualizing %d changed instances", len(misclass))

    corrected_cells: list[tuple[np.ndarray, str, str]] = []
    worsened_cells: list[tuple[np.ndarray, str, str]] = []

    for mc in misclass:
        pred = get_pred_by_id(preds, mc["instance_id"])
        if pred is None:
            log.warning("Pred not found: %s", mc["instance_id"])
            continue

        img_path = VAL_IMAGES / mc["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            log.warning("Image not found: %s", img_path)
            continue

        crop, ox, oy = crop_around_bbox(img, pred["bbox"], pad=60)
        crop = draw_instance(crop, pred, mc, ox, oy)

        fname = f"{mc['changed_by_grad']}_{mc['instance_id']}.jpg"
        cv2.imwrite(str(VIS_DIR / fname), crop)

        label = f"{mc['instance_id'].split('_')[-1]} | GT:{mc['gt']} YOLO:{mc['yolo_pred']} Hyb:{mc['hybrid_pred']}"
        cell = (crop, label, mc["changed_by_grad"])
        if mc["changed_by_grad"] == "corrected":
            corrected_cells.append(cell)
        else:
            worsened_cells.append(cell)

    all_cells = corrected_cells + worsened_cells
    grid = make_grid(all_cells, max_cols=3)
    grid_path = OUTPUT_DIR / "misclass_grid.png"
    cv2.imwrite(str(grid_path), grid)
    log.info("Saved grid: %s (%dx%d)", grid_path, grid.shape[1], grid.shape[0])

    log.info("Saved %d individual crops to %s", len(all_cells), VIS_DIR)


if __name__ == "__main__":
    main()
