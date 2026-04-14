#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train.py — YOLOv8n 基线训练脚本
使用 Ultralytics YOLO 框架，读取 dataset.yaml 配置进行训练。
训练完成后自动评估并输出 mAP50、mAP50-95。

用法：
    conda activate iiot
    python 03_src/train/train.py
"""

import os
import sys
import glob
import shutil
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置 — 均相对于项目根目录
# ──────────────────────────────────────────────
# 支持: python train.py  或  python 03_src/train/train.py
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 03_src/train -> 03_src -> IIoT_Competition

DATASET_YAML = PROJECT_ROOT / "02_models" / "configs" / "dataset.yaml"
WEIGHTS_DIR  = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR     = PROJECT_ROOT / "02_models" / "logs"

# ──────────────────────────────────────────────
# 训练超参数
# ──────────────────────────────────────────────
PRETRAINED   = "yolov8n.pt"   # 预训练权重 (nano)
EPOCHS       = 50
BATCH        = 16
IMGSZ        = 640
DEVICE       = 0              # GPU id, 0 = 第一块 GPU
WORKERS      = 0              # Windows 下设0避免页面文件不足
PROJECT_NAME = "defect_det"   # ultralytics 内部项目名
EXPERIMENT   = "yolov8n_baseline"


def ensure_dirs():
    """创建所需的目录结构"""
    for d in [WEIGHTS_DIR, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 权重目录: {WEIGHTS_DIR}")
    print(f"[INFO] 日志目录:  {LOGS_DIR}")


def check_dataset_yaml():
    """检查 dataset.yaml 是否存在"""
    if not DATASET_YAML.exists():
        print(f"[ERROR] 找不到数据集配置: {DATASET_YAML}")
        print("请先运行数据准备脚本: python 03_src/preprocess/02_convert_yolo.py")
        sys.exit(1)
    print(f"[INFO] 数据集配置: {DATASET_YAML}")
    return str(DATASET_YAML)


def train(data_yaml: str):
    """执行 YOLOv8 训练"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("  YOLOv8n 工业表面缺陷检测 — 基线训练")
    print("=" * 60)
    print(f"  预训练权重 : {PRETRAINED}")
    print(f"  数据集配置 : {data_yaml}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch Size : {BATCH}")
    print(f"  Image Size : {IMGSZ}")
    print(f"  Device     : CUDA:{DEVICE}")
    print("=" * 60 + "\n")

    # 加载预训练模型
    model = YOLO(PRETRAINED)

    # 开始训练
    results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
        project=str(LOGS_DIR),
        name=EXPERIMENT,
        exist_ok=True,
        # 增强参数（默认值，可后续调优）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        # 其他
        patience=10,       # early stopping patience
        save=True,
        save_period=-1,    # 只保存 best 和 last
        val=True,
        plots=True,
        verbose=True,
    )

    return model, results


def copy_best_weights():
    """将最佳权重复制到 02_models/weights/ 目录"""
    best_src = LOGS_DIR / EXPERIMENT / "weights" / "best.pt"
    last_src = LOGS_DIR / EXPERIMENT / "weights" / "last.pt"

    if best_src.exists():
        shutil.copy2(best_src, WEIGHTS_DIR / "best.pt")
        print(f"[INFO] 已复制 best.pt -> {WEIGHTS_DIR / 'best.pt'}")
    if last_src.exists():
        shutil.copy2(last_src, WEIGHTS_DIR / "last.pt")
        print(f"[INFO] 已复制 last.pt -> {WEIGHTS_DIR / 'last.pt'}")


def evaluate(model):
    """训练完成后在验证集上评估，输出 mAP"""
    print("\n" + "=" * 60)
    print("  训练完成，开始自动评估")
    print("=" * 60 + "\n")

    metrics = model.val(
        split="val",
        plots=True,
        verbose=True,
    )

    # 核心指标
    box     = metrics.box     # BoxMetrics object
    mp      = box.mp          # mean precision
    mr      = box.mr          # mean recall
    map50   = box.m50         # mAP@0.5
    map5095 = box.m5095       # mAP@0.5:0.95

    print("\n" + "=" * 60)
    print("  评估结果汇总")
    print("=" * 60)
    print(f"  Mean Precision :  {mp:.4f}")
    print(f"  Mean Recall    :  {mr:.4f}")
    print(f"  mAP@0.5        :  {map50:.4f}")
    print(f"  mAP@0.5:0.95   :  {map5095:.4f}")
    print("=" * 60)

    # 每类 AP
    names   = metrics.names       # {0: 'crazing', 1: 'inclusion', ...}
    ap50    = box.ap50            # per-class AP@0.5
    ap      = box.ap              # per-class AP@0.5:0.95

    print("\n各类别 AP 详情:")
    print(f"  {'类别':<20s}  {'AP@0.5':>8s}  {'AP@0.5:0.95':>12s}")
    print("  " + "-" * 44)
    for i, name in names.items():
        print(f"  {name:<20s}  {ap50[i]:8.4f}  {ap[i]:12.4f}")

    # 保存指标到文本文件
    report_path = LOGS_DIR / EXPERIMENT / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("YOLOv8n 基线训练评估报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Mean Precision :  {mp:.4f}\n")
        f.write(f"Mean Recall    :  {mr:.4f}\n")
        f.write(f"mAP@0.5        :  {map50:.4f}\n")
        f.write(f"mAP@0.5:0.95   :  {map5095:.4f}\n\n")
        f.write(f"{'类别':<20s}  {'AP@0.5':>8s}  {'AP@0.5:0.95':>12s}\n")
        f.write("-" * 44 + "\n")
        for i, name in names.items():
            f.write(f"{name:<20s}  {ap50[i]:8.4f}  {ap[i]:12.4f}\n")

    print(f"\n[INFO] 评估报告已保存: {report_path}")

    return metrics


def main():
    # 1. 准备目录
    ensure_dirs()

    # 2. 检查数据集
    data_yaml = check_dataset_yaml()

    # 3. 训练
    model, results = train(data_yaml)

    # 4. 复制权重
    copy_best_weights()

    # 5. 自动评估
    metrics = evaluate(model)

    print("\n[DONE] 训练流程全部完成!")
    print(f"  最佳权重: {WEIGHTS_DIR / 'best.pt'}")
    print(f"  训练日志: {LOGS_DIR / EXPERIMENT}")


if __name__ == "__main__":
    main()
