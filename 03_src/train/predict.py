#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
predict.py — 推理预测脚本
加载训练好的 YOLOv8 模型，从验证集中随机选取 6 张图片进行推理，
将检测结果图保存到 06_outputs/screenshots/。

用法：
    conda activate iiot
    python 03_src/train/predict.py
"""

import os
import sys
import random
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).resolve().parent
PROJECT_ROOT  = SCRIPT_DIR.parent.parent

WEIGHTS_DIR   = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR      = PROJECT_ROOT / "02_models" / "logs"
VAL_IMAGE_DIR = PROJECT_ROOT / "01_data" / "processed" / "images" / "val"
SCREENSHOTS_DIR = PROJECT_ROOT / "06_outputs" / "screenshots"
BEST_WEIGHT   = WEIGHTS_DIR / "best.pt"

# 推理参数
IMGSZ    = 640
DEVICE   = 0
CONF     = 0.25        # 置信度阈值
IOU      = 0.45        # NMS IOU 阈值
NUM_IMGS = 6           # 随机选取图片数


def ensure_dirs():
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def find_best_weight():
    """查找最佳权重文件"""
    if BEST_WEIGHT.exists():
        return str(BEST_WEIGHT)

    # 从训练日志中查找
    exp_dirs = sorted(LOGS_DIR.glob("yolov8n_baseline*/weights/best.pt"))
    if exp_dirs:
        return str(exp_dirs[-1])

    print("[ERROR] 找不到训练好的权重文件!")
    print(f"  预期路径: {BEST_WEIGHT}")
    print("请先运行训练脚本: python 03_src/train/train.py")
    sys.exit(1)


def get_val_images(num=6):
    """从验证集目录随机选取指定数量的图片"""
    if not VAL_IMAGE_DIR.exists():
        print(f"[ERROR] 验证集图片目录不存在: {VAL_IMAGE_DIR}")
        print("请先运行数据准备脚本: python 03_src/preprocess/02_convert_yolo.py")
        sys.exit(1)

    # 支持的图片格式
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    all_images = [
        p for p in VAL_IMAGE_DIR.iterdir()
        if p.suffix.lower() in extensions
    ]

    if not all_images:
        print(f"[ERROR] 验证集目录为空: {VAL_IMAGE_DIR}")
        sys.exit(1)

    print(f"[INFO] 验证集共 {len(all_images)} 张图片")

    # 随机选取
    num = min(num, len(all_images))
    selected = random.sample(all_images, num)

    print(f"[INFO] 随机选取 {num} 张图片进行推理:")
    for img in selected:
        print(f"  - {img.name}")

    return selected


def run_prediction(model, image_paths):
    """对选中的图片进行推理并保存结果"""
    print("\n" + "=" * 60)
    print("  开始推理预测")
    print("=" * 60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []

    for i, img_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] 推理: {img_path.name}")

        # 推理
        result = model.predict(
            source=str(img_path),
            imgsz=IMGSZ,
            device=DEVICE,
            conf=CONF,
            iou=IOU,
            save=False,
            verbose=False,
        )

        # 统计检测结果
        if result and len(result) > 0:
            r = result[0]
            num_boxes = len(r.boxes)
            if num_boxes > 0:
                classes = r.boxes.cls.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                class_names = [r.names[int(c)] for c in classes]
                print(f"  检测到 {num_boxes} 个缺陷:")
                for j, (cname, conf) in enumerate(zip(class_names, confs)):
                    print(f"    [{j+1}] {cname}: {conf:.3f}")
            else:
                print(f"  未检测到缺陷")
        results.append((img_path, result))

    return results


def save_results(model, results):
    """保存带标注的检测结果图"""
    print("\n" + "=" * 60)
    print("  保存检测结果图")
    print("=" * 60)

    saved_files = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for i, (img_path, result) in enumerate(results):
        if result and len(result) > 0:
            r = result[0]

            # 构造保存文件名
            stem = img_path.stem
            save_name = f"{stem}_pred_{timestamp}.jpg"
            save_path = SCREENSHOTS_DIR / save_name

            # 使用 ultralytics 内置方法保存标注图
            r.save(filename=str(save_path))

            saved_files.append(save_path)
            print(f"  [{i+1}] 保存: {save_path}")
        else:
            print(f"  [{i+1}] 跳过 (无结果)")

    return saved_files


def run_and_save_with_plot(model, image_paths):
    """
    使用 model.predict 的 save=True 模式保存结果图。
    同时为每张图生成单独的标注结果。
    """
    import cv2
    import numpy as np

    print("\n" + "=" * 60)
    print("  推理并保存结果")
    print("=" * 60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_files = []

    for i, img_path in enumerate(image_paths):
        print(f"\n[{i+1}/{len(image_paths)}] {img_path.name}")

        # 推理
        results = model.predict(
            source=str(img_path),
            imgsz=IMGSZ,
            device=DEVICE,
            conf=CONF,
            iou=IOU,
            save=False,
            verbose=False,
        )

        if results and len(results) > 0:
            r = results[0]
            num_boxes = len(r.boxes)

            # 打印检测信息
            if num_boxes > 0:
                classes = r.boxes.cls.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                class_names = [r.names[int(c)] for c in classes]
                print(f"  检测到 {num_boxes} 个缺陷:")
                for j, (cname, conf) in enumerate(zip(class_names, confs)):
                    print(f"    - {cname}: {conf:.3f}")
            else:
                print(f"  未检测到缺陷 (置信度阈值={CONF})")

            # 保存结果图 — 使用 plot() 方法绘制
            save_name = f"{img_path.stem}_det_{timestamp}.jpg"
            save_path = SCREENSHOTS_DIR / save_name

            # r.plot() 返回带标注的 BGR numpy 数组
            annotated = r.plot()
            cv2.imwrite(str(save_path), annotated)
            saved_files.append(save_path)
            print(f"  保存: {save_path}")

    return saved_files


def generate_summary(saved_files, model):
    """生成推理汇总信息"""
    print("\n" + "=" * 60)
    print("  推理汇总")
    print("=" * 60)
    print(f"  模型权重  : {BEST_WEIGHT}")
    print(f"  置信度阈值: {CONF}")
    print(f"  IOU 阈值  : {IOU}")
    print(f"  图片尺寸  : {IMGSZ}")
    print(f"  检测图片数: {len(saved_files)}")
    print(f"  保存目录  : {SCREENSHOTS_DIR}")
    print("=" * 60)


def main():
    # 设置随机种子，保证可复现
    random.seed(42)

    # 1. 准备目录
    ensure_dirs()

    # 2. 查找权重
    weight_path = find_best_weight()
    print(f"[INFO] 加载权重: {weight_path}")

    # 3. 加载模型
    from ultralytics import YOLO
    model = YOLO(weight_path)
    print(f"[INFO] 模型加载成功")

    # 4. 选取验证图片
    image_paths = get_val_images(NUM_IMGS)

    # 5. 推理并保存
    saved_files = run_and_save_with_plot(model, image_paths)

    # 6. 汇总
    generate_summary(saved_files, model)

    print(f"\n[DONE] 推理完成! 结果保存在: {SCREENSHOTS_DIR}/")


if __name__ == "__main__":
    main()
