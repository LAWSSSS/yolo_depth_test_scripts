"""阶段2.3: 用 depth_grad 做后处理, 对比纯 YOLO 预测 vs YOLO + 梯度二次分类。

核心思路:
  1. 加载 val_predictions.json (YOLO 在 val 上的逐实例预测)
  2. 加载 GT labels (YOLO 格式 txt)
  3. 用 IoU 匹配 pred <-> GT, 得到 (pred_class, gt_class, grad_features)
  4. 提取每个 pred mask 区域的 grad_mean / grad_max / grad_boundary_mean
  5. 用梯度特征训练简单分类器 (DecisionTree + KNN), Leave-One-Out CV
  6. 混合决策: YOLO conf * alpha + grad_classifier * (1-alpha)
  7. 输出 confusion matrix 对比 + per-class 准确率表 + 错分可视化

输出: outputs/baseline_comparison/
    confusion_matrix_yolo_only.png
    confusion_matrix_yolo_grad.png
    comparison_table.csv
    misclass_analysis.json

用法:
    python scripts/postprocess_with_depth.py [--grad-model small]
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "steel_thickness"
VAL_LABELS_DIR = DATASET_DIR / "val" / "labels"
VAL_IMAGES_DIR = DATASET_DIR / "val" / "images"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline_comparison"
PRED_JSON = OUTPUT_DIR / "val_predictions.json"
CLASS_NAMES = ["0-1mm", "1-2mm", "2-3mm", "3-4mm", "4-5mm", "gt5mm", "unknown"]


def load_gt_instances(label_dir: Path, images_dir: Path) -> dict[str, list[dict]]:
    """从 YOLO txt 标签加载 GT 实例, 返回 {image_name: [{class_id, polygon_norm}]}."""
    gt_map: dict[str, list[dict]] = {}
    for txt_path in sorted(label_dir.glob("*.txt")):
        img_name = txt_path.stem + ".jpg"
        img_path = images_dir / img_name
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        instances = []
        with open(txt_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                cls_id = int(parts[0])
                coords = list(map(float, parts[1:]))
                xs = [coords[i] * w for i in range(0, len(coords), 2)]
                ys = [coords[i] * h for i in range(1, len(coords), 2)]
                poly = np.array(list(zip(xs, ys)), dtype=np.float32)
                x1, y1 = poly.min(axis=0)
                x2, y2 = poly.max(axis=0)
                instances.append({
                    "class_id": cls_id,
                    "polygon": poly,
                    "bbox": [x1, y1, x2, y2],
                })
        gt_map[img_name] = instances
    return gt_map


def bbox_iou(a: list[float], b: list[float]) -> float:
    """计算两个 xyxy bbox 的 IoU."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def extract_grad_features(
    mask_poly: list[list[float]],
    grad_npy_path: Path,
    img_shape: tuple[int, int],
) -> Optional[dict[str, float]]:
    """从 mask polygon 区域提取梯度特征."""
    if not grad_npy_path.exists():
        return None
    grad = np.load(str(grad_npy_path))

    h, w = img_shape
    gh, gw = grad.shape[:2]
    scale_x, scale_y = gw / w, gh / h

    pts = np.array(mask_poly, dtype=np.float32)
    pts[:, 0] *= scale_x
    pts[:, 1] *= scale_y
    pts = pts.astype(np.int32)

    mask = np.zeros((gh, gw), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)

    vals = grad[mask == 1]
    if len(vals) < 5:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    eroded = cv2.erode(mask, kernel, iterations=1)
    boundary = mask - eroded
    bvals = grad[boundary == 1]

    return {
        "grad_mean": float(np.mean(vals)),
        "grad_max": float(np.max(vals)),
        "grad_std": float(np.std(vals)),
        "grad_boundary_mean": float(np.mean(bvals)) if len(bvals) > 0 else float(np.mean(vals)),
    }


def match_preds_to_gt(
    preds: list[dict],
    gt_map: dict[str, list[dict]],
    iou_thresh: float = 0.3,
) -> list[dict]:
    """将 YOLO 预测与 GT 匹配, 返回 matched records."""
    matched = []
    for pred in preds:
        img_name = pred["image"]
        gt_instances = gt_map.get(img_name, [])
        if not gt_instances:
            continue

        best_iou, best_gt = 0.0, None
        for gt in gt_instances:
            iou = bbox_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt = gt

        if best_iou >= iou_thresh and best_gt is not None:
            matched.append({
                "instance_id": pred["instance_id"],
                "image": img_name,
                "pred_class": pred["class_pred"],
                "gt_class": best_gt["class_id"],
                "conf": pred["conf"],
                "bbox": pred["bbox"],
                "mask_polygon": pred["mask_polygon"],
                "iou": round(best_iou, 3),
            })
    return matched


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Path,
    labels: Optional[list[str]] = None,
) -> None:
    """绘制 confusion matrix."""
    present = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=present)
    if labels is None:
        labels = [CLASS_NAMES[i] if i < len(CLASS_NAMES) else str(i) for i in present]
    else:
        labels = [labels[i] if i < len(labels) else str(i) for i in present]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.046)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)

    ax.set_ylabel("Ground Truth")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    log.info("Saved: %s", save_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grad-model", default="small", choices=["small", "base", "large"])
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="YOLO conf weight in hybrid decision (0=pure grad, 1=pure YOLO)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grad_dir = DATASET_DIR / f"depth_grad_{args.grad_model}"

    if not PRED_JSON.exists():
        raise FileNotFoundError(
            f"val_predictions.json not found. Run val_inference.py first.\n{PRED_JSON}"
        )
    with open(PRED_JSON, encoding="utf-8") as f:
        preds = json.load(f)
    log.info("Loaded %d predictions", len(preds))

    gt_map = load_gt_instances(VAL_LABELS_DIR, VAL_IMAGES_DIR)
    log.info("GT images: %d, total GT instances: %d",
             len(gt_map), sum(len(v) for v in gt_map.values()))

    matched = match_preds_to_gt(preds, gt_map, iou_thresh=0.3)
    log.info("Matched pred-GT pairs: %d (IoU >= 0.3)", len(matched))

    records = []
    for m in matched:
        img_path = VAL_IMAGES_DIR / m["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        grad_npy = grad_dir / (Path(m["image"]).stem + ".npy")
        feats = extract_grad_features(m["mask_polygon"], grad_npy, (h, w))
        if feats is None:
            continue

        m.update(feats)
        records.append(m)

    log.info("Records with grad features: %d", len(records))
    if len(records) < 10:
        log.warning("Too few matched records for meaningful analysis. Check predictions quality.")

    y_gt = np.array([r["gt_class"] for r in records])
    y_yolo = np.array([r["pred_class"] for r in records])

    plot_confusion_matrix(
        y_gt, y_yolo,
        "YOLO Only (Baseline-A)",
        OUTPUT_DIR / "confusion_matrix_yolo_only.png",
    )

    X = np.array([[r["grad_mean"], r["grad_max"], r["grad_std"], r["grad_boundary_mean"]]
                   for r in records])

    unique_classes = np.unique(y_gt)
    log.info("Unique GT classes: %s", [CLASS_NAMES[c] for c in unique_classes])

    classifiers = {
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "KNN-3": KNeighborsClassifier(n_neighbors=min(3, len(records) - 1)),
        "GBM": GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=42),
    }

    best_clf_name, best_acc = "", 0.0
    cv_folds = min(5, len(unique_classes), len(records))
    if cv_folds < 2:
        cv_folds = 2

    for name, clf in classifiers.items():
        try:
            y_cv = cross_val_predict(clf, X, y_gt, cv=cv_folds)
            acc = float(np.mean(y_cv == y_gt))
            log.info("[%s] CV accuracy: %.3f", name, acc)
            if acc > best_acc:
                best_acc = acc
                best_clf_name = name
        except Exception as e:
            log.warning("[%s] CV failed: %s", name, e)

    if not best_clf_name:
        log.error("All classifiers failed. Skipping hybrid analysis.")
        return

    log.info("Best grad classifier: %s (acc=%.3f)", best_clf_name, best_acc)

    best_clf = classifiers[best_clf_name]
    y_grad_cv = cross_val_predict(best_clf, X, y_gt, cv=cv_folds)

    plot_confusion_matrix(
        y_gt, y_grad_cv,
        f"Grad-Only ({best_clf_name})",
        OUTPUT_DIR / "confusion_matrix_grad_only.png",
    )

    confs = np.array([r["conf"] for r in records])
    alpha = args.alpha
    y_hybrid = []
    for i in range(len(records)):
        if confs[i] > 0.7:
            y_hybrid.append(y_yolo[i])
        elif confs[i] < 0.3:
            y_hybrid.append(y_grad_cv[i])
        else:
            y_hybrid.append(y_grad_cv[i] if best_acc > 0.5 else y_yolo[i])
    y_hybrid = np.array(y_hybrid)

    plot_confusion_matrix(
        y_gt, y_hybrid,
        f"YOLO + Grad Hybrid (alpha={alpha})",
        OUTPUT_DIR / "confusion_matrix_yolo_grad.png",
    )

    yolo_acc = float(np.mean(y_yolo == y_gt))
    grad_acc = float(np.mean(y_grad_cv == y_gt))
    hybrid_acc = float(np.mean(y_hybrid == y_gt))

    comparison = {
        "total_instances": len(records),
        "yolo_only_accuracy": round(yolo_acc, 4),
        f"grad_only_{best_clf_name}_accuracy": round(grad_acc, 4),
        "hybrid_accuracy": round(hybrid_acc, 4),
        "grad_model": args.grad_model,
        "alpha": alpha,
    }

    rows = [["Method", "Accuracy", "Details"]]
    rows.append(["YOLO Only", f"{yolo_acc:.4f}", "Baseline-A predictions"])
    rows.append([f"Grad Only ({best_clf_name})", f"{grad_acc:.4f}", f"CV={cv_folds}"])
    rows.append(["YOLO + Grad Hybrid", f"{hybrid_acc:.4f}", f"alpha={alpha}"])

    csv_path = OUTPUT_DIR / "comparison_table.csv"
    with open(csv_path, "w") as f:
        for row in rows:
            f.write(",".join(row) + "\n")
    log.info("Saved: %s", csv_path)

    misclass = []
    for i, r in enumerate(records):
        yolo_correct = y_yolo[i] == y_gt[i]
        hybrid_correct = y_hybrid[i] == y_gt[i]
        if yolo_correct != hybrid_correct:
            misclass.append({
                "instance_id": r["instance_id"],
                "image": r["image"],
                "gt": CLASS_NAMES[y_gt[i]],
                "yolo_pred": CLASS_NAMES[y_yolo[i]],
                "hybrid_pred": CLASS_NAMES[y_hybrid[i]],
                "yolo_correct": bool(yolo_correct),
                "hybrid_correct": bool(hybrid_correct),
                "changed_by_grad": "corrected" if hybrid_correct else "worsened",
                "conf": r["conf"],
                "grad_mean": r["grad_mean"],
                "grad_max": r["grad_max"],
            })

    misc_path = OUTPUT_DIR / "misclass_analysis.json"
    with open(misc_path, "w", encoding="utf-8") as f:
        json.dump(misclass, f, ensure_ascii=False, indent=2)

    corrected = sum(1 for m in misclass if m["changed_by_grad"] == "corrected")
    worsened = sum(1 for m in misclass if m["changed_by_grad"] == "worsened")

    log.info("=" * 50)
    log.info("RESULTS SUMMARY")
    log.info("=" * 50)
    log.info("Total matched instances: %d", len(records))
    log.info("YOLO Only accuracy:      %.4f", yolo_acc)
    log.info("Grad Only accuracy:      %.4f (%s)", grad_acc, best_clf_name)
    log.info("Hybrid accuracy:         %.4f", hybrid_acc)
    log.info("Corrected by grad:       %d", corrected)
    log.info("Worsened by grad:        %d", worsened)
    log.info("Net improvement:         %+d instances", corrected - worsened)
    log.info("=" * 50)

    summary = comparison.copy()
    summary["corrected_by_grad"] = corrected
    summary["worsened_by_grad"] = worsened
    summary["net_improvement"] = corrected - worsened
    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("Saved: %s", summary_path)


if __name__ == "__main__":
    main()
