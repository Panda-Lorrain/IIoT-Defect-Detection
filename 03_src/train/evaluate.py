#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate.py — 模型评估脚本
加载训练好的 YOLOv8 模型，在验证集上进行详细评估：
  - 混淆矩阵
  - PR 曲线
  - F1-Confidence 曲线
  - 各类 AP 详情
  - 推理速度 (FPS)
结果保存到 06_outputs/reports/

用法：
    conda activate iiot
    python 03_src/train/evaluate.py
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

WEIGHTS_DIR  = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR     = PROJECT_ROOT / "02_models" / "logs"
REPORTS_DIR  = PROJECT_ROOT / "06_outputs" / "reports"
BEST_WEIGHT  = WEIGHTS_DIR / "best.pt"

# 评估参数
IMGSZ  = 640
BATCH  = 16
DEVICE = 0


def ensure_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def find_best_weight():
    """查找最佳权重文件"""
    if BEST_WEIGHT.exists():
        return str(BEST_WEIGHT)

    # 尝试从训练日志目录查找
    exp_dirs = sorted(LOGS_DIR.glob("yolov8n_baseline*/weights/best.pt"))
    if exp_dirs:
        return str(exp_dirs[-1])

    print("[ERROR] 找不到训练好的权重文件!")
    print(f"  预期路径: {BEST_WEIGHT}")
    print("请先运行训练脚本: python 03_src/train/train.py")
    sys.exit(1)


def evaluate_model(weight_path: str):
    """加载模型并进行完整评估"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("  YOLOv8 模型详细评估")
    print("=" * 60)
    print(f"  模型权重 : {weight_path}")
    print(f"  Image Size: {IMGSZ}")
    print(f"  Device    : CUDA:{DEVICE}")
    print("=" * 60 + "\n")

    # 加载模型
    model = YOLO(weight_path)

    # 运行验证集评估（ultralytics 自动生成 PR 曲线、混淆矩阵等）
    metrics = model.val(
        split="val",
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        plots=True,       # 生成所有曲线
        save_json=False,
        save_hybrid=False,
        verbose=True,
    )

    return model, metrics


def measure_fps(model):
    """测量推理速度 (FPS)"""
    import torch
    import numpy as np

    print("\n" + "-" * 40)
    print("  推理速度测试")
    print("-" * 40)

    # Warm up
    dummy = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for _ in range(10):
        model.predict(dummy, imgsz=IMGSZ, device=DEVICE, verbose=False)

    # 正式测试
    num_iters = 100
    times = []
    for _ in range(num_iters):
        img = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        model.predict(img, imgsz=IMGSZ, device=DEVICE, verbose=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_time = sum(times) / len(times)
    fps = 1.0 / avg_time

    print(f"  单张推理延迟 : {avg_time * 1000:.2f} ms")
    print(f"  推理速度 (FPS): {fps:.1f}")

    # Ultralytics 自带的统计
    speed_info = model.predict(
        np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8),
        imgsz=IMGSZ, device=DEVICE, verbose=False
    )
    if speed_info:
        s = speed_info[0].speed
        print(f"\n  [Ultralytics 统计]")
        print(f"    预处理  : {s.get('preprocess', 0):.1f} ms")
        print(f"    推理    : {s.get('inference', 0):.1f} ms")
        print(f"    后处理  : {s.get('postprocess', 0):.1f} ms")

    return avg_time, fps


def copy_reports_to_output(metrics):
    """将训练日志中的图表复制到 06_outputs/reports/"""
    # Ultralytics val() 的输出保存在日志目录下
    # 查找最新的 val 输出目录
    log_search = LOGS_DIR.glob("yolov8n_baseline*")

    # Ultralytics val 保存的图表文件
    chart_files = [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "P_curve.png",
        "R_curve.png",
        "F1_curve.png",
        "PR_curve.png",
    ]

    # val 输出可能在 logs 目录的子目录或 save_dir
    # 从 metrics 获取保存路径
    save_dir = None
    if hasattr(metrics, 'save_dir'):
        save_dir = Path(metrics.save_dir)
    else:
        # 尝试从日志目录找最新 val 目录
        candidates = sorted(LOGS_DIR.glob("yolov8n_baseline*/val*"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
        if candidates:
            save_dir = candidates[-1]
        else:
            # 尝试从 train 目录找
            candidates = sorted(LOGS_DIR.glob("yolov8n_baseline*/"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
            if candidates:
                save_dir = candidates[-1]

    copied = []
    if save_dir and save_dir.exists():
        for fname in chart_files:
            src = save_dir / fname
            if not src.exists():
                # 可能图表保存在上级目录
                src = save_dir.parent / fname
            if src.exists():
                dst = REPORTS_DIR / fname
                import shutil
                shutil.copy2(src, dst)
                copied.append(fname)
                print(f"  [COPY] {fname} -> {dst}")
    else:
        print(f"  [WARN] 未找到图表输出目录")

    return copied


def generate_report(metrics, avg_time, fps):
    """生成详细评估报告"""
    box      = metrics.box
    names    = metrics.names
    ap50     = box.ap50
    ap       = box.ap
    precision = box.p    # per-class
    recall    = box.r    # per-class

    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("  YOLOv8n 工业表面缺陷检测 — 详细评估报告")
    report_lines.append("=" * 70)
    report_lines.append(f"  生成时间 : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")

    # 总体指标
    report_lines.append("-" * 70)
    report_lines.append("  一、总体指标")
    report_lines.append("-" * 70)
    report_lines.append(f"  Mean Precision (mP)   : {box.mp:.4f}")
    report_lines.append(f"  Mean Recall    (mR)   : {box.mr:.4f}")
    report_lines.append(f"  mAP@0.5              : {box.m50:.4f}")
    report_lines.append(f"  mAP@0.5:0.95         : {box.m5095:.4f}")
    report_lines.append("")

    # 各类详情
    report_lines.append("-" * 70)
    report_lines.append("  二、各类别详细指标")
    report_lines.append("-" * 70)
    header = f"  {'类别':<20s} {'Precision':>10s} {'Recall':>10s} {'AP@0.5':>10s} {'AP@0.5:95':>10s}"
    report_lines.append(header)
    report_lines.append("  " + "-" * 62)
    for i, name in names.items():
        line = f"  {name:<20s} {precision[i]:10.4f} {recall[i]:10.4f} {ap50[i]:10.4f} {ap[i]:10.4f}"
        report_lines.append(line)
    report_lines.append("")

    # 推理速度
    report_lines.append("-" * 70)
    report_lines.append("  三、推理速度")
    report_lines.append("-" * 70)
    report_lines.append(f"  单张推理延迟  : {avg_time * 1000:.2f} ms")
    report_lines.append(f"  FPS           : {fps:.1f}")
    report_lines.append("")

    # 模型信息
    report_lines.append("-" * 70)
    report_lines.append("  四、模型信息")
    report_lines.append("-" * 70)
    try:
        from ultralytics import YOLO
        m = YOLO(str(BEST_WEIGHT)) if BEST_WEIGHT.exists() else None
        if m:
            info = m.info()
            report_lines.append(f"  参数量 (Params) : {info.get('parameters', 'N/A')}")
            report_lines.append(f"  GFLOPs          : {info.get('GFLOPs', 'N/A')}")
            report_lines.append(f"  模型大小        : {BEST_WEIGHT.stat().st_size / 1024 / 1024:.2f} MB")
    except Exception as e:
        report_lines.append(f"  [获取模型信息失败: {e}]")
    report_lines.append("")
    report_lines.append("=" * 70)

    report_text = "\n".join(report_lines)

    # 打印到控制台
    print(report_text)

    # 保存到文件
    report_file = REPORTS_DIR / f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n[INFO] 评估报告已保存: {report_file}")

    return report_text


def main():
    # 1. 准备目录
    ensure_dirs()

    # 2. 查找权重
    weight_path = find_best_weight()
    print(f"[INFO] 加载权重: {weight_path}")

    # 3. 评估
    model, metrics = evaluate_model(weight_path)

    # 4. 复制图表
    print("\n[INFO] 复制评估图表到输出目录...")
    copy_reports_to_output(metrics)

    # 5. FPS 测试
    avg_time, fps = measure_fps(model)

    # 6. 生成报告
    generate_report(metrics, avg_time, fps)

    print(f"\n[DONE] 评估完成! 报告保存在: {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
