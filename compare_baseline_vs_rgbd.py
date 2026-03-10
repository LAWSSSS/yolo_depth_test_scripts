"""阶段3A: 对比 Baseline-A (纯 RGB) vs RGBD 4ch 训练结果。

读取两组 results.csv, 生成:
  - comparison_table.csv (最佳 epoch 指标对比)
  - convergence_curves.png (loss + mAP 训练曲线叠加)
  - summary.json

用法:
    python scripts/compare_baseline_vs_rgbd.py
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_CSV = PROJECT_ROOT / "runs" / "segment" / "baseline_rgb" / "results.csv"
RGBD_CSV = PROJECT_ROOT / "runs" / "segment" / "rgbd_4ch" / "results.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "rgbd_comparison"


def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df


def best_metrics(df: pd.DataFrame) -> dict:
    mask_map50_col = [c for c in df.columns if "mAP50(M)" in c][0]
    mask_map5095_col = [c for c in df.columns if "mAP50-95(M)" in c][0]
    box_map50_col = [c for c in df.columns if "mAP50(B)" in c][0]
    box_map5095_col = [c for c in df.columns if "mAP50-95(B)" in c][0]
    prec_m_col = [c for c in df.columns if "precision(M)" in c][0]
    recall_m_col = [c for c in df.columns if "recall(M)" in c][0]

    best_idx = df[mask_map50_col].idxmax()
    row = df.iloc[best_idx]

    return {
        "best_epoch": int(row["epoch"]),
        "total_epochs": int(df["epoch"].max()),
        "mAP50_mask": round(float(row[mask_map50_col]), 4),
        "mAP50-95_mask": round(float(row[mask_map5095_col]), 4),
        "mAP50_box": round(float(row[box_map50_col]), 4),
        "mAP50-95_box": round(float(row[box_map5095_col]), 4),
        "precision_mask": round(float(row[prec_m_col]), 4),
        "recall_mask": round(float(row[recall_m_col]), 4),
    }


def plot_convergence(
    df_baseline: pd.DataFrame, df_rgbd: pd.DataFrame, save_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ("metrics/mAP50(M)", "Mask mAP50"),
        ("metrics/mAP50-95(M)", "Mask mAP50-95"),
        ("train/cls_loss", "Train cls_loss"),
        ("train/seg_loss", "Train seg_loss"),
    ]

    for ax, (col_pattern, title) in zip(axes.ravel(), metrics):
        col_b = [c for c in df_baseline.columns if col_pattern.replace("metrics/", "").replace("train/", "") in c]
        col_r = [c for c in df_rgbd.columns if col_pattern.replace("metrics/", "").replace("train/", "") in c]

        if col_b and col_r:
            ax.plot(df_baseline["epoch"], df_baseline[col_b[0]], label="Baseline RGB", linewidth=1.5)
            ax.plot(df_rgbd["epoch"], df_rgbd[col_r[0]], label="RGBD 4ch", linewidth=1.5, linestyle="--")
            ax.set_title(title, fontsize=12)
            ax.set_xlabel("Epoch")
            ax.legend()
            ax.grid(True, alpha=0.3)

    fig.suptitle("Baseline RGB vs RGBD 4ch Convergence", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    log.info("Saved: %s", save_path)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BASELINE_CSV.exists():
        raise FileNotFoundError(f"Baseline results not found: {BASELINE_CSV}")
    if not RGBD_CSV.exists():
        raise FileNotFoundError(f"RGBD results not found: {RGBD_CSV}")

    df_b = load_results(BASELINE_CSV)
    df_r = load_results(RGBD_CSV)

    m_b = best_metrics(df_b)
    m_r = best_metrics(df_r)

    rows = [
        ["Metric", "Baseline RGB", "RGBD 4ch", "Delta"],
        ["Best Epoch", str(m_b["best_epoch"]), str(m_r["best_epoch"]), ""],
        ["Total Epochs", str(m_b["total_epochs"]), str(m_r["total_epochs"]), ""],
        ["mAP50 (Mask)", f"{m_b['mAP50_mask']:.4f}", f"{m_r['mAP50_mask']:.4f}",
         f"{m_r['mAP50_mask'] - m_b['mAP50_mask']:+.4f}"],
        ["mAP50-95 (Mask)", f"{m_b['mAP50-95_mask']:.4f}", f"{m_r['mAP50-95_mask']:.4f}",
         f"{m_r['mAP50-95_mask'] - m_b['mAP50-95_mask']:+.4f}"],
        ["mAP50 (Box)", f"{m_b['mAP50_box']:.4f}", f"{m_r['mAP50_box']:.4f}",
         f"{m_r['mAP50_box'] - m_b['mAP50_box']:+.4f}"],
        ["mAP50-95 (Box)", f"{m_b['mAP50-95_box']:.4f}", f"{m_r['mAP50-95_box']:.4f}",
         f"{m_r['mAP50-95_box'] - m_b['mAP50-95_box']:+.4f}"],
        ["Precision (Mask)", f"{m_b['precision_mask']:.4f}", f"{m_r['precision_mask']:.4f}",
         f"{m_r['precision_mask'] - m_b['precision_mask']:+.4f}"],
        ["Recall (Mask)", f"{m_b['recall_mask']:.4f}", f"{m_r['recall_mask']:.4f}",
         f"{m_r['recall_mask'] - m_b['recall_mask']:+.4f}"],
    ]

    csv_path = OUTPUT_DIR / "comparison_table.csv"
    with open(csv_path, "w") as f:
        for row in rows:
            f.write(",".join(row) + "\n")
    log.info("Saved: %s", csv_path)

    plot_convergence(df_b, df_r, OUTPUT_DIR / "convergence_curves.png")

    summary = {
        "baseline_rgb": m_b,
        "rgbd_4ch": m_r,
        "delta_mAP50_mask": round(m_r["mAP50_mask"] - m_b["mAP50_mask"], 4),
        "delta_mAP50-95_mask": round(m_r["mAP50-95_mask"] - m_b["mAP50-95_mask"], 4),
    }
    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("Saved: %s", summary_path)

    log.info("=" * 50)
    log.info("COMPARISON SUMMARY")
    log.info("=" * 50)
    for row in rows[1:]:
        log.info("%-20s  Baseline: %s  RGBD: %s  Delta: %s", row[0], row[1], row[2], row[3])
    log.info("=" * 50)


if __name__ == "__main__":
    main()
