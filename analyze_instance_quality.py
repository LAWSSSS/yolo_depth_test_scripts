"""类别无关的实例检测 & mask 质量对比: Baseline RGB vs RGBD 4ch。

不看分类对不对，只看：
  1. 每张图检测到多少个实例（vs GT）
  2. class-agnostic mask IoU（匈牙利匹配）
  3. mask 覆盖率 / 完整度
  4. 边界精度

输出到 outputs/instance_quality_analysis/

用法:
    python scripts/analyze_instance_quality.py --device 7
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT = Path(__file__).resolve().parent.parent
DS = PROJECT / "datasets" / "steel_thickness"
VAL_IMG_DIR = DS / "val" / "images"
VAL_LBL_DIR = DS / "val" / "labels"
VAL_RGBD_DIR = DS / "val_rgbd" / "images"
BASELINE_WEIGHTS = PROJECT / "runs" / "segment" / "baseline_rgb" / "weights" / "best.pt"
RGBD_WEIGHTS = PROJECT / "runs" / "segment" / "rgbd_4ch" / "weights" / "best.pt"
OUT_DIR = PROJECT / "outputs" / "instance_quality_analysis"

IOU_THRESHOLDS = [0.3, 0.5, 0.7]
CLASS_NAMES = ["0-1mm", "1-2mm", "2-3mm", "3-4mm", "4-5mm", "gt5mm", "unknown"]


def parse_yolo_seg_labels(txt_path: Path, img_h: int, img_w: int) -> List[np.ndarray]:
    """解析 YOLO seg 标注文件，返回每个实例的二值 mask 列表."""
    masks = []
    if not txt_path.exists():
        return masks
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = list(map(float, parts[1:]))
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= img_w
            pts[:, 1] *= img_h
            pts = pts.astype(np.int32)
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            masks.append(mask)
    return masks


def compute_iou_matrix(gt_masks: List[np.ndarray], pred_masks: List[np.ndarray]) -> np.ndarray:
    """计算 GT masks 与 Pred masks 之间的 IoU 矩阵."""
    n_gt, n_pred = len(gt_masks), len(pred_masks)
    if n_gt == 0 or n_pred == 0:
        return np.zeros((n_gt, n_pred))
    iou_mat = np.zeros((n_gt, n_pred), dtype=np.float32)
    for i, gm in enumerate(gt_masks):
        for j, pm in enumerate(pred_masks):
            inter = np.logical_and(gm, pm).sum()
            union = np.logical_or(gm, pm).sum()
            iou_mat[i, j] = inter / union if union > 0 else 0.0
    return iou_mat


def match_instances(iou_mat: np.ndarray, threshold: float) -> List[Tuple[int, int, float]]:
    """匈牙利匹配，返回 (gt_idx, pred_idx, iou) 列表."""
    if iou_mat.size == 0:
        return []
    cost = 1.0 - iou_mat
    gt_idx, pred_idx = linear_sum_assignment(cost)
    matches = []
    for gi, pi in zip(gt_idx, pred_idx):
        if iou_mat[gi, pi] >= threshold:
            matches.append((int(gi), int(pi), float(iou_mat[gi, pi])))
    return matches


def mask_boundary_iou(gt_mask: np.ndarray, pred_mask: np.ndarray, dilation: int = 3) -> float:
    """计算边界 IoU: 只看 mask 边界附近像素的重合度."""
    kernel = np.ones((dilation, dilation), np.uint8)
    gt_boundary = cv2.dilate(gt_mask, kernel) - cv2.erode(gt_mask, kernel)
    pred_boundary = cv2.dilate(pred_mask, kernel) - cv2.erode(pred_mask, kernel)
    inter = np.logical_and(gt_boundary, pred_boundary).sum()
    union = np.logical_or(gt_boundary, pred_boundary).sum()
    return float(inter / union) if union > 0 else 0.0


def run_inference(model: YOLO, img_source, device: str, imgsz: int = 640) -> list:
    """统一推理接口."""
    results = model.predict(
        source=img_source,
        device=device,
        imgsz=imgsz,
        conf=0.25,
        iou=0.7,
        save=False,
        verbose=False,
    )
    return results


def extract_pred_masks(results, img_h: int, img_w: int) -> List[np.ndarray]:
    """从 YOLO Results 中提取二值 mask 列表."""
    masks_out = []
    if results and results[0].masks is not None:
        raw = results[0].masks.data.cpu().numpy()
        for i in range(raw.shape[0]):
            m = cv2.resize(raw[i], (img_w, img_h), interpolation=cv2.INTER_LINEAR)
            masks_out.append((m > 0.5).astype(np.uint8))
    return masks_out


def analyze_one_image(
    img_name: str,
    gt_masks: List[np.ndarray],
    pred_masks_rgb: List[np.ndarray],
    pred_masks_rgbd: List[np.ndarray],
) -> dict:
    """对一张图做完整的类别无关分析."""
    n_gt = len(gt_masks)
    n_rgb = len(pred_masks_rgb)
    n_rgbd = len(pred_masks_rgbd)

    gt_total_area = sum(m.sum() for m in gt_masks) if gt_masks else 0

    row = {
        "image": img_name,
        "gt_instances": n_gt,
        "gt_total_area_px": int(gt_total_area),
        "rgb_instances": n_rgb,
        "rgbd_instances": n_rgbd,
        "rgb_instance_delta": n_rgb - n_gt,
        "rgbd_instance_delta": n_rgbd - n_gt,
    }

    for model_tag, pred_masks in [("rgb", pred_masks_rgb), ("rgbd", pred_masks_rgbd)]:
        iou_mat = compute_iou_matrix(gt_masks, pred_masks)
        pred_total_area = sum(m.sum() for m in pred_masks) if pred_masks else 0
        overlap_area = 0
        if gt_masks and pred_masks:
            gt_union = np.zeros_like(gt_masks[0], dtype=np.uint8)
            for m in gt_masks:
                gt_union = np.logical_or(gt_union, m).astype(np.uint8)
            pred_union = np.zeros_like(pred_masks[0], dtype=np.uint8)
            for m in pred_masks:
                pred_union = np.logical_or(pred_union, m).astype(np.uint8)
            overlap_area = int(np.logical_and(gt_union, pred_union).sum())

        row[f"{model_tag}_total_area_px"] = int(pred_total_area)
        coverage = overlap_area / gt_total_area if gt_total_area > 0 else 0
        row[f"{model_tag}_gt_coverage"] = round(coverage, 4)

        for thr in IOU_THRESHOLDS:
            matches = match_instances(iou_mat, thr)
            recall = len(matches) / n_gt if n_gt > 0 else 0
            mean_iou = np.mean([m[2] for m in matches]) if matches else 0
            row[f"{model_tag}_recall@{thr}"] = round(recall, 4)
            row[f"{model_tag}_matched@{thr}"] = len(matches)
            row[f"{model_tag}_mean_iou@{thr}"] = round(float(mean_iou), 4)

        all_matches = match_instances(iou_mat, 0.1)
        boundary_ious = []
        for gi, pi, _ in all_matches:
            boundary_ious.append(mask_boundary_iou(gt_masks[gi], pred_masks[pi]))
        row[f"{model_tag}_mean_boundary_iou"] = round(float(np.mean(boundary_ious)), 4) if boundary_ious else 0.0

    return row


def draw_comparison_grid(
    img_bgr: np.ndarray,
    gt_masks: List[np.ndarray],
    pred_masks_rgb: List[np.ndarray],
    pred_masks_rgbd: List[np.ndarray],
    img_name: str,
    save_dir: Path,
) -> None:
    """画一张三列对比图: GT | Baseline RGB | RGBD 4ch."""
    h, w = img_bgr.shape[:2]

    def overlay_masks(base: np.ndarray, masks: List[np.ndarray], color_seed: int = 0) -> np.ndarray:
        out = base.copy()
        np.random.seed(color_seed)
        for i, m in enumerate(masks):
            color = np.random.randint(60, 255, 3).tolist()
            colored = np.zeros_like(out)
            colored[:] = color
            mask_bool = m.astype(bool)
            out[mask_bool] = cv2.addWeighted(out, 0.5, colored, 0.5, 0)[mask_bool]
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 2)
        return out

    gt_vis = overlay_masks(img_bgr, gt_masks, color_seed=42)
    rgb_vis = overlay_masks(img_bgr, pred_masks_rgb, color_seed=123)
    rgbd_vis = overlay_masks(img_bgr, pred_masks_rgbd, color_seed=123)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(gt_vis, f"GT: {len(gt_masks)} instances", (10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(rgb_vis, f"RGB: {len(pred_masks_rgb)} instances", (10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(rgbd_vis, f"RGBD: {len(pred_masks_rgbd)} instances", (10, 30), font, 0.8, (255, 255, 255), 2)

    canvas = np.concatenate([gt_vis, rgb_vis, rgbd_vis], axis=1)

    scale = min(1.0, 3000 / canvas.shape[1])
    if scale < 1.0:
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    stem = Path(img_name).stem
    cv2.imwrite(str(save_dir / f"{stem}_comparison.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="7")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    for sub in ["vis", "tables", "charts"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    log.info("Loading Baseline RGB model ...")
    model_rgb = YOLO(str(BASELINE_WEIGHTS))

    log.info("Loading RGBD 4ch model ...")
    model_rgbd = YOLO(str(RGBD_WEIGHTS))

    val_images = sorted(VAL_IMG_DIR.glob("*.jpg"))
    log.info("Val images: %d", len(val_images))

    all_rows = []

    for img_path in val_images:
        img_name = img_path.name
        stem = img_path.stem
        log.info("Processing: %s", img_name)

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            log.warning("Cannot read %s, skip", img_name)
            continue
        h, w = img_bgr.shape[:2]

        lbl_path = VAL_LBL_DIR / f"{stem}.txt"
        gt_masks = parse_yolo_seg_labels(lbl_path, h, w)

        res_rgb = run_inference(model_rgb, str(img_path), args.device, args.imgsz)
        pred_masks_rgb = extract_pred_masks(res_rgb, h, w)

        npy_path = VAL_RGBD_DIR / f"{stem}.npy"
        if npy_path.exists():
            rgbd = np.load(str(npy_path))
            res_rgbd = run_inference(model_rgbd, rgbd, args.device, args.imgsz)
            pred_masks_rgbd = extract_pred_masks(res_rgbd, h, w)
        else:
            log.warning("No .npy for %s, using RGB fallback", img_name)
            res_rgbd = run_inference(model_rgbd, str(img_path), args.device, args.imgsz)
            pred_masks_rgbd = extract_pred_masks(res_rgbd, h, w)

        row = analyze_one_image(img_name, gt_masks, pred_masks_rgb, pred_masks_rgbd)
        all_rows.append(row)

        draw_comparison_grid(img_bgr, gt_masks, pred_masks_rgb, pred_masks_rgbd, img_name, OUT_DIR / "vis")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "tables" / "per_image_instance_quality.csv", index=False)
    log.info("Saved per_image_instance_quality.csv")

    # --- 汇总统计 ---
    summary = {
        "total_val_images": len(df),
        "total_gt_instances": int(df["gt_instances"].sum()),
    }

    for tag in ["rgb", "rgbd"]:
        summary[f"{tag}_total_predicted"] = int(df[f"{tag}_instances"].sum())
        summary[f"{tag}_detection_rate"] = round(
            df[f"{tag}_instances"].sum() / df["gt_instances"].sum(), 4
        ) if df["gt_instances"].sum() > 0 else 0
        summary[f"{tag}_mean_gt_coverage"] = round(float(df[f"{tag}_gt_coverage"].mean()), 4)
        for thr in IOU_THRESHOLDS:
            total_matched = int(df[f"{tag}_matched@{thr}"].sum())
            total_gt = int(df["gt_instances"].sum())
            summary[f"{tag}_recall@{thr}"] = round(total_matched / total_gt, 4) if total_gt > 0 else 0
            summary[f"{tag}_mean_iou@{thr}"] = round(float(df[f"{tag}_mean_iou@{thr}"].mean()), 4)
        summary[f"{tag}_mean_boundary_iou"] = round(float(df[f"{tag}_mean_boundary_iou"].mean()), 4)

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log.info("Saved summary.json")

    # --- 对比汇总 CSV ---
    comp_rows = []
    metric_pairs = [
        ("总预测实例数", "total_predicted"),
        ("检测率 (pred/gt)", "detection_rate"),
        ("GT 面积覆盖率", "mean_gt_coverage"),
        ("Recall@0.3", "recall@0.3"),
        ("Recall@0.5", "recall@0.5"),
        ("Recall@0.7", "recall@0.7"),
        ("Mean IoU@0.3", "mean_iou@0.3"),
        ("Mean IoU@0.5", "mean_iou@0.5"),
        ("Mean IoU@0.7", "mean_iou@0.7"),
        ("Boundary IoU", "mean_boundary_iou"),
    ]
    for label, key in metric_pairs:
        rgb_val = summary.get(f"rgb_{key}", 0)
        rgbd_val = summary.get(f"rgbd_{key}", 0)
        delta = rgbd_val - rgb_val if isinstance(rgb_val, (int, float)) else ""
        comp_rows.append({
            "指标": label,
            "Baseline_RGB": rgb_val,
            "RGBD_4ch": rgbd_val,
            "Delta": f"{delta:+.4f}" if isinstance(delta, float) else str(delta),
            "RGBD更好": "Yes" if isinstance(delta, (int, float)) and delta > 0 else "No",
        })
    comp_rows.insert(0, {
        "指标": "GT 实例总数",
        "Baseline_RGB": summary["total_gt_instances"],
        "RGBD_4ch": summary["total_gt_instances"],
        "Delta": "",
        "RGBD更好": "",
    })
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "tables" / "instance_quality_comparison.csv", index=False)
    log.info("Saved instance_quality_comparison.csv")

    # --- 图表 ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    x = np.arange(len(df))
    w_bar = 0.25
    ax.bar(x - w_bar, df["gt_instances"], w_bar, label="GT", color="#4CAF50", alpha=0.8)
    ax.bar(x, df["rgb_instances"], w_bar, label="RGB", color="#2196F3", alpha=0.8)
    ax.bar(x + w_bar, df["rgbd_instances"], w_bar, label="RGBD", color="#FF5722", alpha=0.8)
    ax.set_xlabel("Image Index")
    ax.set_ylabel("Instance Count")
    ax.set_title("Per-Image Instance Count: GT vs RGB vs RGBD")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    thresholds = IOU_THRESHOLDS
    rgb_recalls = [summary[f"rgb_recall@{t}"] for t in thresholds]
    rgbd_recalls = [summary[f"rgbd_recall@{t}"] for t in thresholds]
    x_t = np.arange(len(thresholds))
    ax.bar(x_t - 0.18, rgb_recalls, 0.35, label="RGB", color="#2196F3", alpha=0.85)
    ax.bar(x_t + 0.18, rgbd_recalls, 0.35, label="RGBD", color="#FF5722", alpha=0.85)
    ax.set_xticks(x_t)
    ax.set_xticklabels([f"IoU≥{t}" for t in thresholds])
    ax.set_ylabel("Recall")
    ax.set_title("Class-Agnostic Detection Recall")
    for i, (rv, bv) in enumerate(zip(rgb_recalls, rgbd_recalls)):
        ax.text(i - 0.18, rv + 0.01, f"{rv:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, bv + 0.01, f"{bv:.3f}", ha="center", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 0]
    labels_cov = ["GT Coverage", "Boundary IoU"]
    rgb_vals = [summary["rgb_mean_gt_coverage"], summary["rgb_mean_boundary_iou"]]
    rgbd_vals = [summary["rgbd_mean_gt_coverage"], summary["rgbd_mean_boundary_iou"]]
    x_c = np.arange(len(labels_cov))
    ax.bar(x_c - 0.18, rgb_vals, 0.35, label="RGB", color="#2196F3", alpha=0.85)
    ax.bar(x_c + 0.18, rgbd_vals, 0.35, label="RGBD", color="#FF5722", alpha=0.85)
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_cov)
    ax.set_title("Mask Quality Metrics")
    for i, (rv, bv) in enumerate(zip(rgb_vals, rgbd_vals)):
        ax.text(i - 0.18, rv + 0.005, f"{rv:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, bv + 0.005, f"{bv:.3f}", ha="center", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    rgb_coverage_per = df["rgb_gt_coverage"].values
    rgbd_coverage_per = df["rgbd_gt_coverage"].values
    ax.scatter(rgb_coverage_per, rgbd_coverage_per, c="#9C27B0", alpha=0.7, s=50, edgecolors="white")
    lim_max = max(rgb_coverage_per.max(), rgbd_coverage_per.max()) * 1.1
    ax.plot([0, lim_max], [0, lim_max], "k--", alpha=0.3, label="y=x")
    ax.set_xlabel("RGB GT Coverage")
    ax.set_ylabel("RGBD GT Coverage")
    ax.set_title("Per-Image GT Coverage: RGB vs RGBD")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.suptitle("Instance Detection & Mask Quality Analysis (Class-Agnostic)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "charts" / "instance_quality_charts.png", dpi=150)
    plt.close(fig)
    log.info("Saved instance_quality_charts.png")

    # --- 打印结论 ---
    log.info("=" * 65)
    log.info("INSTANCE QUALITY ANALYSIS SUMMARY")
    log.info("=" * 65)
    log.info("GT total instances: %d", summary["total_gt_instances"])
    log.info("")
    log.info("%-30s  %-12s  %-12s  %-8s", "Metric", "RGB", "RGBD", "Winner")
    log.info("-" * 65)
    for label, key in metric_pairs:
        rv = summary.get(f"rgb_{key}", 0)
        bv = summary.get(f"rgbd_{key}", 0)
        winner = "RGBD" if bv > rv else ("RGB" if rv > bv else "TIE")
        log.info("%-30s  %-12s  %-12s  %-8s", label, f"{rv}", f"{bv}", winner)
    log.info("=" * 65)

    log.info("\nAll outputs -> %s", OUT_DIR)


if __name__ == "__main__":
    main()
