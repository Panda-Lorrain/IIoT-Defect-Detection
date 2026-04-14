#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""评估 + 推理，不重新训练"""
import os, shutil, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "03_src" / "train"))

WEIGHTS_DIR = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR = PROJECT_ROOT / "02_models" / "logs"
SCREENSHOTS_DIR = PROJECT_ROOT / "06_outputs" / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. 加载 best.pt 评估 ──
from ultralytics import YOLO

best_pt = WEIGHTS_DIR / "best.pt"
if not best_pt.exists():
    best_pt = LOGS_DIR / "yolov8n_baseline" / "weights" / "best.pt"

print(f"[INFO] 加载模型: {best_pt}")
model = YOLO(str(best_pt))

print("\n" + "=" * 60)
print("  验证集评估")
print("=" * 60)

data_yaml = str(PROJECT_ROOT / "02_models" / "configs" / "dataset.yaml")
metrics = model.val(data=data_yaml, split="val", plots=True, verbose=True, workers=0)

box = metrics.box
print(f"\n  Mean Precision : {box.mp:.4f}")
print(f"  Mean Recall    : {box.mr:.4f}")
print(f"  mAP@0.5        : {box.map50:.4f}")
print(f"  mAP@0.5:0.95   : {box.map:.4f}")

# 保存评估报告
report_path = LOGS_DIR / "yolov8n_baseline" / "evaluation_report.txt"
names = metrics.names
ap50 = box.ap50
ap = box.ap
with open(report_path, "w", encoding="utf-8") as f:
    f.write("YOLOv8n 基线训练评估报告\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Mean Precision : {box.mp:.4f}\n")
    f.write(f"Mean Recall    : {box.mr:.4f}\n")
    f.write(f"mAP@0.5        : {box.map50:.4f}\n")
    f.write(f"mAP@0.5:0.95   : {box.map:.4f}\n\n")
    f.write(f"{'类别':<20s}  {'AP@0.5':>8s}  {'AP@0.5:0.95':>12s}\n")
    f.write("-" * 44 + "\n")
    for i, name in names.items():
        f.write(f"{name:<20s}  {ap50[i]:8.4f}  {ap[i]:12.4f}\n")
print(f"[INFO] 评估报告: {report_path}")

# ── 2. 推理测试图 ──
print("\n" + "=" * 60)
print("  推理测试 — 生成检测结果图")
print("=" * 60)

val_dir = PROJECT_ROOT / "01_data" / "processed" / "images" / "val"
if val_dir.exists():
    import random
    images = [f for f in os.listdir(val_dir) if f.endswith((".jpg", ".png"))]
    # 每类选 1 张
    samples = {}
    for img_name in images:
        cls = img_name.rsplit("_", 1)[0]
        if cls not in samples:
            samples[cls] = img_name
    
    count = 0
    for cls_name, img_name in samples.items():
        img_path = str(val_dir / img_name)
        results = model.predict(img_path, conf=0.25, save=True,
                                project=str(SCREENSHOTS_DIR), name="",
                                exist_ok=True, verbose=False)
        # 也复制预测图
        for r in results:
            save_dir = SCREENSHOTS_DIR
            annotated = r.plot()
            import cv2
            cv2.imwrite(str(save_dir / f"detected_{img_name}"), annotated)
        count += 1
        print(f"  [{count}/{len(samples)}] {img_name} — {len(results[0].boxes)} defects")
    
    print(f"\n[INFO] 检测结果图保存到: {SCREENSHOTS_DIR}")
    print(f"[INFO] 共 {count} 张")
else:
    print(f"[WARN] 验证集目录不存在: {val_dir}")

print("\n[DONE] 评估 + 推理全部完成!")
