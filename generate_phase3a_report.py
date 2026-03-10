"""阶段3A 完整报告: Baseline RGB vs RGBD 4ch 对比分析。

输出到 outputs/phase3a_report/ 下,可直接打包下载:
  tables/       CSV 表格 (Notion 可直接粘贴)
  curves/       训练曲线对比图
  confusion_matrices/  混淆矩阵对比
  val_samples/  验证集预测可视化
  summary.json  全部数字汇总

用法:
    python scripts/generate_phase3a_report.py
"""

import json
import logging
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT = Path(__file__).resolve().parent.parent
BASELINE_DIR = PROJECT / "runs" / "segment" / "baseline_rgb"
RGBD_DIR = PROJECT / "runs" / "segment" / "rgbd_4ch"
REPORT_DIR = PROJECT / "outputs" / "phase3a_report"


def load_csv(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p)
    df.columns = df.columns.str.strip()
    return df


def col(df: pd.DataFrame, pattern: str) -> str:
    matches = [c for c in df.columns if pattern in c]
    return matches[0] if matches else ""


def best_row(df: pd.DataFrame, metric_col: str) -> pd.Series:
    return df.loc[df[metric_col].idxmax()]


def main() -> None:
    for sub in ["tables", "curves", "confusion_matrices", "val_samples"]:
        (REPORT_DIR / sub).mkdir(parents=True, exist_ok=True)

    df_b = load_csv(BASELINE_DIR / "results.csv")
    df_r = load_csv(RGBD_DIR / "results.csv")

    map50m = col(df_b, "mAP50(M)")
    map5095m = col(df_b, "mAP50-95(M)")
    map50b = col(df_b, "mAP50(B)")
    map5095b = col(df_b, "mAP50-95(B)")
    precm = col(df_b, "precision(M)")
    recm = col(df_b, "recall(M)")
    precb = col(df_b, "precision(B)")
    recb = col(df_b, "recall(B)")

    def extract(df: pd.DataFrame, label: str) -> dict:
        r = best_row(df, map50m)
        return {
            "method": label,
            "best_epoch": int(r["epoch"]),
            "total_epochs": int(df["epoch"].max()),
            "mAP50_mask": round(float(r[map50m]), 4),
            "mAP50-95_mask": round(float(r[map5095m]), 4),
            "mAP50_box": round(float(r[map50b]), 4),
            "mAP50-95_box": round(float(r[map5095b]), 4),
            "precision_mask": round(float(r[precm]), 4),
            "recall_mask": round(float(r[recm]), 4),
            "precision_box": round(float(r[precb]), 4),
            "recall_box": round(float(r[recb]), 4),
        }

    mb = extract(df_b, "Baseline RGB (3ch)")
    mr = extract(df_r, "RGBD 4ch (depth_grad)")

    # --- Table 1: 总览对比 ---
    metrics = ["mAP50_mask", "mAP50-95_mask", "mAP50_box", "mAP50-95_box",
               "precision_mask", "recall_mask", "precision_box", "recall_box"]
    rows = []
    for m in metrics:
        delta = mr[m] - mb[m]
        rows.append({
            "Metric": m,
            "Baseline_RGB": f"{mb[m]:.4f}",
            "RGBD_4ch": f"{mr[m]:.4f}",
            "Delta": f"{delta:+.4f}",
            "Improved": "Yes" if delta > 0 else "No",
        })
    rows.insert(0, {"Metric": "best_epoch", "Baseline_RGB": str(mb["best_epoch"]),
                     "RGBD_4ch": str(mr["best_epoch"]), "Delta": "", "Improved": ""})
    rows.insert(1, {"Metric": "total_epochs", "Baseline_RGB": str(mb["total_epochs"]),
                     "RGBD_4ch": str(mr["total_epochs"]), "Delta": "", "Improved": ""})
    pd.DataFrame(rows).to_csv(REPORT_DIR / "tables" / "comparison_overview.csv", index=False)
    log.info("Saved comparison_overview.csv")

    # --- Table 2: 逐 epoch 关键指标 (两组合并) ---
    key_cols = ["epoch", map50m, map5095m, map50b, map5095b]
    df_b_sel = df_b[key_cols].copy()
    df_b_sel.columns = ["epoch", "mAP50_M", "mAP50-95_M", "mAP50_B", "mAP50-95_B"]
    df_b_sel["method"] = "Baseline_RGB"
    df_r_sel = df_r[key_cols].copy()
    df_r_sel.columns = ["epoch", "mAP50_M", "mAP50-95_M", "mAP50_B", "mAP50-95_B"]
    df_r_sel["method"] = "RGBD_4ch"
    pd.concat([df_b_sel, df_r_sel]).to_csv(REPORT_DIR / "tables" / "epoch_metrics.csv", index=False)
    log.info("Saved epoch_metrics.csv")

    # --- Table 3: 训练配置对比 ---
    config_rows = [
        {"Parameter": "imgsz", "Baseline_RGB": "640", "RGBD_4ch": "640"},
        {"Parameter": "batch", "Baseline_RGB": "16", "RGBD_4ch": "16"},
        {"Parameter": "channels", "Baseline_RGB": "3 (RGB)", "RGBD_4ch": "4 (RGB+depth_grad)"},
        {"Parameter": "model", "Baseline_RGB": "yolov8n-seg", "RGBD_4ch": "yolov8n-seg (ch=4)"},
        {"Parameter": "epochs_run", "Baseline_RGB": str(mb["total_epochs"]), "RGBD_4ch": str(mr["total_epochs"])},
        {"Parameter": "patience", "Baseline_RGB": "30", "RGBD_4ch": "30"},
        {"Parameter": "extra_params", "Baseline_RGB": "0", "RGBD_4ch": "144 (first conv 4th ch)"},
        {"Parameter": "depth_norm", "Baseline_RGB": "N/A", "RGBD_4ch": "p99.5 clip -> [0,255] uint8"},
    ]
    pd.DataFrame(config_rows).to_csv(REPORT_DIR / "tables" / "config_comparison.csv", index=False)
    log.info("Saved config_comparison.csv")

    # --- Curves ---
    plot_specs = [
        (map50m, "Mask mAP50", "higher is better"),
        (map5095m, "Mask mAP50-95", "higher is better"),
        (map50b, "Box mAP50", "higher is better"),
        ("train/cls_loss", "Train cls_loss", "lower is better"),
        ("train/seg_loss", "Train seg_loss", "lower is better"),
        ("train/box_loss", "Train box_loss", "lower is better"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, (c, title, note) in zip(axes.ravel(), plot_specs):
        cb = col(df_b, c.replace("metrics/", "").replace("train/", ""))
        cr = col(df_r, c.replace("metrics/", "").replace("train/", ""))
        if cb and cr:
            ax.plot(df_b["epoch"], df_b[cb], label="Baseline RGB", linewidth=1.5, color="#2196F3")
            ax.plot(df_r["epoch"], df_r[cr], label="RGBD 4ch", linewidth=1.5, color="#FF5722", linestyle="--")
            ax.set_title(f"{title}\n({note})", fontsize=11)
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
    fig.suptitle("Baseline RGB vs RGBD 4ch — Training Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "curves" / "convergence_comparison.png", dpi=150)
    plt.close(fig)
    log.info("Saved convergence_comparison.png")

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(df_b["epoch"], df_b[col(df_b, "mAP50(M)")], label="Baseline RGB — mAP50(M)", linewidth=2, color="#2196F3")
    ax2.plot(df_r["epoch"], df_r[col(df_r, "mAP50(M)")], label="RGBD 4ch — mAP50(M)", linewidth=2, color="#FF5722", linestyle="--")
    ax2.plot(df_b["epoch"], df_b[col(df_b, "mAP50-95(M)")], label="Baseline RGB — mAP50-95(M)", linewidth=1.5, color="#2196F3", alpha=0.5)
    ax2.plot(df_r["epoch"], df_r[col(df_r, "mAP50-95(M)")], label="RGBD 4ch — mAP50-95(M)", linewidth=1.5, color="#FF5722", alpha=0.5, linestyle="--")
    best_b_epoch = mb["best_epoch"]
    best_r_epoch = mr["best_epoch"]
    ax2.axvline(best_b_epoch, color="#2196F3", linestyle=":", alpha=0.5, label=f"Baseline best @ep{best_b_epoch}")
    ax2.axvline(best_r_epoch, color="#FF5722", linestyle=":", alpha=0.5, label=f"RGBD best @ep{best_r_epoch}")
    ax2.set_title("Mask mAP Comparison (Key Metric)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(REPORT_DIR / "curves" / "mask_mAP_comparison.png", dpi=150)
    plt.close(fig2)
    log.info("Saved mask_mAP_comparison.png")

    # --- Bar chart ---
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    labels = ["mAP50\n(Mask)", "mAP50-95\n(Mask)", "mAP50\n(Box)", "mAP50-95\n(Box)", "Precision\n(Mask)", "Recall\n(Mask)"]
    vals_b = [mb["mAP50_mask"], mb["mAP50-95_mask"], mb["mAP50_box"], mb["mAP50-95_box"], mb["precision_mask"], mb["recall_mask"]]
    vals_r = [mr["mAP50_mask"], mr["mAP50-95_mask"], mr["mAP50_box"], mr["mAP50-95_box"], mr["precision_mask"], mr["recall_mask"]]
    x = np.arange(len(labels))
    w = 0.35
    bars1 = ax3.bar(x - w/2, vals_b, w, label="Baseline RGB", color="#2196F3", alpha=0.85)
    bars2 = ax3.bar(x + w/2, vals_r, w, label="RGBD 4ch", color="#FF5722", alpha=0.85)
    ax3.set_ylabel("Score")
    ax3.set_title("Best Epoch Metrics Comparison", fontsize=13, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax3.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width()/2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
    fig3.tight_layout()
    fig3.savefig(REPORT_DIR / "curves" / "metrics_bar_comparison.png", dpi=150)
    plt.close(fig3)
    log.info("Saved metrics_bar_comparison.png")

    # --- Copy confusion matrices and val predictions ---
    for name, src_dir in [("baseline_rgb", BASELINE_DIR), ("rgbd_4ch", RGBD_DIR)]:
        for fn in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
            src = src_dir / fn
            if src.exists():
                shutil.copy2(src, REPORT_DIR / "confusion_matrices" / f"{name}_{fn}")
        for fn in ["val_batch0_pred.jpg", "val_batch0_labels.jpg"]:
            src = src_dir / fn
            if src.exists():
                shutil.copy2(src, REPORT_DIR / "val_samples" / f"{name}_{fn}")
        results_png = src_dir / "results.png"
        if results_png.exists():
            shutil.copy2(results_png, REPORT_DIR / "curves" / f"{name}_results.png")
    log.info("Copied confusion matrices and val samples")

    # --- Summary JSON ---
    summary = {
        "experiment": "Phase 3A: RGBD 4ch Early Fusion vs Baseline RGB",
        "conclusion": (
            "POSITIVE" if mr["mAP50_mask"] > mb["mAP50_mask"]
            else "NEGATIVE" if mr["mAP50_mask"] < mb["mAP50_mask"]
            else "NEUTRAL"
        ),
        "baseline_rgb": mb,
        "rgbd_4ch": mr,
        "delta": {
            "mAP50_mask": round(mr["mAP50_mask"] - mb["mAP50_mask"], 4),
            "mAP50-95_mask": round(mr["mAP50-95_mask"] - mb["mAP50-95_mask"], 4),
            "mAP50_box": round(mr["mAP50_box"] - mb["mAP50_box"], 4),
            "mAP50-95_box": round(mr["mAP50-95_box"] - mb["mAP50-95_box"], 4),
        },
        "notes": [
            "Both models use yolov8n-seg, imgsz=640, batch=16, patience=30",
            "RGBD adds depth_grad as 4th channel (p99.5 clip normalized to uint8)",
            "RGBD model has only 144 extra parameters (first conv 4th channel kernel)",
            "HSV augmentation patched to apply only to RGB channels",
        ],
    }
    with open(REPORT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log.info("Saved summary.json")

    # --- Print summary ---
    log.info("=" * 60)
    log.info("PHASE 3A REPORT SUMMARY")
    log.info("=" * 60)
    log.info("%-25s  Baseline    RGBD 4ch    Delta", "Metric")
    log.info("-" * 60)
    for m in metrics:
        d = mr[m] - mb[m]
        marker = "+" if d > 0 else ""
        log.info("%-25s  %.4f      %.4f      %s%.4f", m, mb[m], mr[m], marker, d)
    log.info("-" * 60)
    log.info("Conclusion: %s", summary["conclusion"])
    log.info("=" * 60)
    log.info("\nAll files saved to: %s", REPORT_DIR)
    log.info("Directory contents:")
    for p in sorted(REPORT_DIR.rglob("*")):
        if p.is_file():
            log.info("  %s", p.relative_to(REPORT_DIR))


if __name__ == "__main__":
    main()
