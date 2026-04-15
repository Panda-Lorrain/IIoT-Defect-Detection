"""
Phase 2 综合训练: YOLOv8s对比 + 超参调优 + 最优模型导出
用基线数据(1440张)而非增强数据，因为基线数据增强效果不佳
"""
import sys
import time
import shutil
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

PROJECT = Path(r"E:\IIoT_Competition")
BASELINE_DATA = PROJECT / "02_models" / "configs" / "dataset.yaml"
AUG_DATA = PROJECT / "01_data" / "augmented" / "dataset_augmented.yaml"
LOGS_DIR = PROJECT / "02_models" / "logs"
WEIGHTS_DIR = PROJECT / "02_models" / "weights"
REPORTS_DIR = PROJECT / "06_outputs" / "reports"

# ── 实验配置 ──
EXPERIMENTS = [
    {
        "name": "yolov8s_baseline",
        "desc": "YOLOv8s 基线 (更大模型)",
        "pretrained": "yolov8s.pt",
        "data": str(BASELINE_DATA),
        "params": {"epochs": 80, "batch": 8, "lr0": 0.01, "workers": 0, "imgsz": 640, "patience": 25},
    },
    {
        "name": "yolov8n_cosine",
        "desc": "YOLOv8n 余弦退火",
        "pretrained": "yolov8n.pt",
        "data": str(BASELINE_DATA),
        "params": {"epochs": 100, "batch": 16, "lr0": 0.01, "cos_lr": True, "workers": 0, "imgsz": 640, "patience": 30},
    },
    {
        "name": "yolov8n_highres",
        "desc": "YOLOv8n 高分辨率",
        "pretrained": "yolov8n.pt",
        "data": str(BASELINE_DATA),
        "params": {"epochs": 80, "batch": 8, "lr0": 0.01, "workers": 0, "imgsz": 1280, "patience": 25},
    },
    {
        # 用增强数据但降低在线增强强度
        "name": "yolov8n_aug_mild",
        "desc": "YOLOv8n 增强数据+温和在线增强",
        "pretrained": "yolov8n.pt",
        "data": str(AUG_DATA),
        "params": {
            "epochs": 80, "batch": 16, "lr0": 0.001, "workers": 0, "imgsz": 640, "patience": 25,
            "hsv_h": 0.005, "hsv_s": 0.1, "hsv_v": 0.1,
            "degrees": 0, "translate": 0.02, "scale": 0.2,
            "fliplr": 0.2, "mosaic": 0.3, "mixup": 0.0,
        },
    },
]

def run_experiment(exp):
    """运行单个实验"""
    print("\n" + "=" * 70)
    print(f"  实验: {exp['name']}")
    print(f"  说明: {exp['desc']}")
    print(f"  数据: {Path(exp['data']).name}")
    print(f"  参数: {exp['params']}")
    print("=" * 70)

    model = YOLO(exp["pretrained"])
    params = exp["params"].copy()
    
    results = model.train(
        data=exp["data"],
        project=str(LOGS_DIR),
        name=exp["name"],
        exist_ok=True,
        seed=42,
        save=True,
        save_period=20,
        val=True,
        plots=True,
        **params,
    )
    
    # 评估
    best_w = LOGS_DIR / exp["name"] / "weights" / "best.pt"
    if best_w.exists():
        m = YOLO(str(best_w))
        metrics = m.val(data=exp["data"], workers=0, batch=params.get("batch", 16))
        result = {
            "name": exp["name"],
            "desc": exp["desc"],
            "map50": float(metrics.box.map50),
            "map": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "per_class": {m.names[i]: float(metrics.box.ap50[i]) for i in range(len(m.names))},
            "best_weight": str(best_w),
            "size_mb": best_w.stat().st_size / (1024*1024),
        }
        print(f"\n  mAP@0.5 = {result['map50']:.4f}, mAP@0.5:0.95 = {result['map']:.4f}")
        return result
    return None

def main():
    print("=" * 70)
    print(f"  Phase 2 综合训练 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  共 {len(EXPERIMENTS)} 个实验")
    print("=" * 70)

    all_results = []
    
    for i, exp in enumerate(EXPERIMENTS):
        print(f"\n[{i+1}/{len(EXPERIMENTS)}] ", end="")
        result = run_experiment(exp)
        if result:
            all_results.append(result)

    # ── 汇总报告 ──
    print("\n\n" + "=" * 70)
    print("  训练完成 - 结果汇总")
    print("=" * 70)

    # 找最优
    if all_results:
        best = max(all_results, key=lambda x: x["map50"])
        print(f"\n  最优模型: {best['name']} ({best['desc']})")
        print(f"  mAP@0.5 = {best['map50']:.4f}")
        print(f"  mAP@0.5:0.95 = {best['map']:.4f}")
        
        for r in all_results:
            print(f"\n  {r['name']:25s}: mAP50={r['map50']:.4f}, mAP50-95={r['map']:.4f}, size={r['size_mb']:.1f}MB")

        # 更新 best.pt
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        best_src = Path(best["best_weight"])
        shutil.copy2(best_src, WEIGHTS_DIR / "best.pt")
        shutil.copy2(best_src, WEIGHTS_DIR / f"best_{best['name']}.pt")
        print(f"\n  best.pt 已更新为 {best['name']}")
        
        # 保存报告
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report = []
        report.append("=" * 70)
        report.append(f"  Phase 2 综合训练报告 - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append("=" * 70)
        report.append(f"  共 {len(all_results)} 个实验\n")
        
        for r in all_results:
            report.append(f"  {r['name']} ({r['desc']})")
            report.append(f"    mAP@0.5 = {r['map50']:.4f}")
            report.append(f"    mAP@0.5:0.95 = {r['map']:.4f}")
            report.append(f"    Precision = {r['precision']:.4f}")
            report.append(f"    Recall = {r['recall']:.4f}")
            report.append(f"    Model Size = {r['size_mb']:.1f} MB")
            report.append(f"    Per-class AP@0.5:")
            for cls, ap in r["per_class"].items():
                report.append(f"      {cls:20s}: {ap:.4f}")
            report.append("")
        
        report.append(f"\n  最优模型: {best['name']} (mAP@0.5 = {best['map50']:.4f})")
        
        report_path = REPORTS_DIR / "phase2_summary.txt"
        report_path.write_text("\n".join(report), encoding="utf-8")
        print(f"  报告已保存: {report_path}")

if __name__ == "__main__":
    main()
