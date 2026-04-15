#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tune.py — 超参调优脚本
执行3组不同超参数的实验，汇总结果到对比表。

实验配置：
  实验1: lr0=0.001, epochs=80 (长训练)
  实验2: lr0=0.01,  epochs=50, cos_lr=True (余弦退火)
  实验3: lr0=0.005, epochs=60, mosaic=0.8, mixup=0.1 (增强策略调整)

用法：
    python 03_src/train/tune.py
"""

import sys
import time
import shutil
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

CONFIGS_DIR   = PROJECT_ROOT / "02_models" / "configs"
LOGS_DIR      = PROJECT_ROOT / "02_models" / "logs"
WEIGHTS_DIR   = PROJECT_ROOT / "02_models" / "weights"
REPORTS_DIR   = PROJECT_ROOT / "06_outputs" / "reports"

# 通用参数
BATCH    = 16
IMGSZ    = 640
DEVICE   = 0
WORKERS  = 0

# 实验配置
EXPERIMENTS = [
    {
        "name": "exp1_long_train",
        "desc": "长训练 (lr=0.001, epochs=80)",
        "pretrained": "yolov8n.pt",
        "params": {
            "lr0": 0.001,
            "epochs": 80,
            "cos_lr": False,
            "mosaic": 1.0,
            "mixup": 0.0,
        },
    },
    {
        "name": "exp2_cosine_lr",
        "desc": "余弦退火 (lr=0.01, epochs=50, cos_lr)",
        "pretrained": "yolov8n.pt",
        "params": {
            "lr0": 0.01,
            "epochs": 50,
            "cos_lr": True,
            "mosaic": 1.0,
            "mixup": 0.0,
        },
    },
    {
        "name": "exp3_augment_tune",
        "desc": "增强调优 (lr=0.005, epochs=60, mosaic=0.8, mixup=0.1)",
        "pretrained": "yolov8n.pt",
        "params": {
            "lr0": 0.005,
            "epochs": 60,
            "cos_lr": False,
            "mosaic": 0.8,
            "mixup": 0.1,
        },
    },
]


def check_dependencies():
    """检查依赖库"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 缺少 ultralytics 库")
        print("请运行: python -m pip install ultralytics")
        sys.exit(1)


def find_dataset_yaml():
    """查找数据集配置文件，优先使用增强版"""
    aug_yaml = PROJECT_ROOT / "01_data" / "augmented" / "dataset_augmented.yaml"
    base_yaml = CONFIGS_DIR / "dataset.yaml"

    if aug_yaml.exists():
        print(f"[INFO] 使用增强数据集配置: {aug_yaml}")
        return str(aug_yaml)
    elif base_yaml.exists():
        print(f"[INFO] 使用基础数据集配置: {base_yaml}")
        return str(base_yaml)
    else:
        print("[ERROR] 找不到数据集配置文件!")
        sys.exit(1)


def run_experiment(data_yaml, exp_cfg):
    """执行单个实验"""
    from ultralytics import YOLO

    params = exp_cfg["params"]

    print("\n" + "=" * 60)
    print(f"  实验: {exp_cfg['desc']}")
    print("=" * 60)
    print(f"  实验名称  : {exp_cfg['name']}")
    print(f"  lr0       : {params['lr0']}")
    print(f"  epochs    : {params['epochs']}")
    print(f"  cos_lr    : {params['cos_lr']}")
    print(f"  mosaic    : {params['mosaic']}")
    print(f"  mixup     : {params['mixup']}")
    print(f"  batch     : {BATCH}")
    print(f"  imgsz     : {IMGSZ}")
    print(f"  device    : CUDA:{DEVICE}")
    print(f"  workers   : {WORKERS}")
    print("=" * 60 + "\n")

    model = YOLO(exp_cfg["pretrained"])

    results = model.train(
        data=data_yaml,
        epochs=params["epochs"],
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
        lr0=params["lr0"],
        cos_lr=params["cos_lr"],
        mosaic=params["mosaic"],
        mixup=params["mixup"],
        project=str(LOGS_DIR),
        name=exp_cfg["name"],
        exist_ok=True,
        patience=15,
        save=True,
        save_period=-1,
        val=True,
        plots=True,
        verbose=True,
    )

    return model


def evaluate_experiment(model, exp_cfg):
    """评估实验结果"""
    params = exp_cfg["params"]

    print(f"\n[INFO] 评估 {exp_cfg['name']}...")

    metrics = model.val(
        split="val",
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        plots=False,
        verbose=False,
    )

    box = metrics.box
    result = {
        "name": exp_cfg["name"],
        "desc": exp_cfg["desc"],
        "lr0": params["lr0"],
        "epochs": params["epochs"],
        "cos_lr": params["cos_lr"],
        "mosaic": params["mosaic"],
        "mixup": params["mixup"],
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }

    # 训练日志中的 best epoch
    csv_path = LOGS_DIR / exp_cfg["name"] / "results.csv"
    if csv_path.exists():
        import csv
        with open(csv_path, "r") as f:
            reader = list(csv.DictReader(f))
            if reader:
                # 找到最佳 epoch (按 val/mAP50)
                best_row = max(reader, key=lambda row: float(row.get("metrics/mAP50(B)", 0)))
                result["best_epoch"] = int(best_row.get("epoch", 0).strip() if isinstance(best_row.get("epoch", 0), str) else best_row.get("epoch", 0))
                train_loss = best_row.get("train/box_loss", "N/A")
                val_loss = best_row.get("val/box_loss", "N/A")
                result["train_box_loss"] = float(train_loss) if train_loss != "N/A" else 0
                result["val_box_loss"] = float(val_loss) if val_loss != "N/A" else 0
    else:
        result["best_epoch"] = "N/A"
        result["train_box_loss"] = 0
        result["val_box_loss"] = 0

    # 模型大小
    best_weight = LOGS_DIR / exp_cfg["name"] / "weights" / "best.pt"
    if best_weight.exists():
        result["model_size_mb"] = best_weight.stat().st_size / (1024 * 1024)
    else:
        result["model_size_mb"] = 0

    return result


def generate_tuning_report(all_results):
    """生成调优对比报告"""
    lines = []
    lines.append("=" * 90)
    lines.append("  超参调优结果对比报告")
    lines.append("=" * 90)
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  基础参数: batch={BATCH}, imgsz={IMGSZ}, workers={WORKERS}")
    lines.append("")

    # 实验配置对比
    lines.append("-" * 90)
    lines.append("  一、实验配置")
    lines.append("-" * 90)
    header = f"  {'实验':<25s} {'lr0':>6s} {'epochs':>7s} {'cos_lr':>7s} {'mosaic':>7s} {'mixup':>6s}"
    lines.append(header)
    lines.append("  " + "-" * 62)
    for r in all_results:
        line = f"  {r['desc']:<25s} {r['lr0']:>6.3f} {r['epochs']:>7d} {str(r['cos_lr']):>7s} {r['mosaic']:>7.1f} {r['mixup']:>6.1f}"
        lines.append(line)
    lines.append("")

    # 结果对比
    lines.append("-" * 90)
    lines.append("  二、训练结果对比")
    lines.append("-" * 90)
    header = f"  {'实验':<25s} {'mAP@0.5':>10s} {'mAP@0.5:95':>11s} {'Precision':>10s} {'Recall':>8s}"
    lines.append(header)
    lines.append("  " + "-" * 68)
    for r in all_results:
        line = f"  {r['desc']:<25s} {r['map50']:>10.4f} {r['map50_95']:>11.4f} {r['precision']:>10.4f} {r['recall']:>8.4f}"
        lines.append(line)
    lines.append("")

    # 训练过程
    lines.append("-" * 90)
    lines.append("  三、训练详情")
    lines.append("-" * 90)
    header = f"  {'实验':<25s} {'Best Ep':>8s} {'Train Loss':>11s} {'Val Loss':>9s} {'Size(MB)':>9s}"
    lines.append(header)
    lines.append("  " + "-" * 66)
    for r in all_results:
        be = r.get("best_epoch", "N/A")
        tl = r.get("train_box_loss", 0)
        vl = r.get("val_box_loss", 0)
        ms = r.get("model_size_mb", 0)
        line = f"  {r['desc']:<25s} {str(be):>8s} {tl:>11.4f} {vl:>9.4f} {ms:>9.2f}"
        lines.append(line)
    lines.append("")

    # 结论
    best_map = max(all_results, key=lambda x: x["map50"])
    best_map95 = max(all_results, key=lambda x: x["map50_95"])

    lines.append("-" * 90)
    lines.append("  四、结论")
    lines.append("-" * 90)
    lines.append(f"  最高 mAP@0.5    : {best_map['desc']} ({best_map['map50']:.4f})")
    lines.append(f"  最高 mAP@0.5:95 : {best_map95['desc']} ({best_map95['map50_95']:.4f})")
    lines.append("")
    lines.append(f"  [推荐] 使用 {best_map['desc']} 的超参数配置")
    lines.append(f"    lr0={best_map['lr0']}, epochs={best_map['epochs']}, "
                 f"cos_lr={best_map['cos_lr']}, mosaic={best_map['mosaic']}, mixup={best_map['mixup']}")
    lines.append("")
    lines.append("=" * 90)

    return "\n".join(lines)


def copy_best_experiment_weights(all_results):
    """复制最优实验的权重"""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    best = max(all_results, key=lambda x: x["map50"])
    best_src = LOGS_DIR / best["name"] / "weights" / "best.pt"

    if best_src.exists():
        # 保存为带实验名的文件
        best_name = f"best_{best['name']}.pt"
        shutil.copy2(best_src, WEIGHTS_DIR / best_name)
        print(f"[INFO] 最优实验权重: {WEIGHTS_DIR / best_name}")

        # 更新 best.pt
        shutil.copy2(best_src, WEIGHTS_DIR / "best.pt")
        print(f"[INFO] best.pt 已更新")


def main():
    print("\n" + "=" * 60)
    print("  超参调优脚本 — Phase 2")
    print("  3组实验对比")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  项目根目录: {PROJECT_ROOT}")
    print("=" * 60 + "\n")

    # 1. 检查依赖
    check_dependencies()

    # 2. 查找数据集配置
    data_yaml = find_dataset_yaml()

    # 3. 准备目录
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # 4. 依次运行实验
    all_results = []
    for i, exp_cfg in enumerate(EXPERIMENTS):
        print(f"\n{'#' * 60}")
        print(f"  实验 {i+1}/{len(EXPERIMENTS)}: {exp_cfg['desc']}")
        print(f"{'#' * 60}")

        model = run_experiment(data_yaml, exp_cfg)
        eval_result = evaluate_experiment(model, exp_cfg)
        all_results.append(eval_result)

        print(f"\n[INFO] 实验 {exp_cfg['name']} 结果:")
        print(f"  mAP@0.5     : {eval_result['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {eval_result['map50_95']:.4f}")
        print(f"  Precision   : {eval_result['precision']:.4f}")
        print(f"  Recall      : {eval_result['recall']:.4f}")

    # 5. 生成对比报告
    print("\n")
    report_text = generate_tuning_report(all_results)
    print(report_text)

    # 6. 保存报告
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "tuning_results.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n[INFO] 调优报告已保存: {report_path}")

    # 7. 复制最优权重
    copy_best_experiment_weights(all_results)

    print(f"\n[DONE] 超参调优完成!")
    print(f"  报告路径: {report_path}")
    print(f"  训练日志: {LOGS_DIR}")


if __name__ == "__main__":
    main()
