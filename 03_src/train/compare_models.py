#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_models.py — 模型对比脚本
依次训练 YOLOv8n 和 YOLOv8s，统一参数训练后对比各项指标，
输出对比表格到终端和 06_outputs/reports/model_comparison.txt，
同时生成对比柱状图。

用法：
    python 03_src/train/compare_models.py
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
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 03_src/train -> 03_src -> IIoT_Competition

CONFIGS_DIR   = PROJECT_ROOT / "02_models" / "configs"
LOGS_DIR      = PROJECT_ROOT / "02_models" / "logs"
WEIGHTS_DIR   = PROJECT_ROOT / "02_models" / "weights"
REPORTS_DIR   = PROJECT_ROOT / "06_outputs" / "reports"

# 训练参数
EPOCHS   = 50
BATCH    = 16
IMGSZ    = 640
DEVICE   = 0
WORKERS  = 0

# 模型配置
MODELS = [
    {"name": "YOLOv8n", "pretrained": "yolov8n.pt", "experiment": "compare_yolov8n"},
    {"name": "YOLOv8s", "pretrained": "yolov8s.pt", "experiment": "compare_yolov8s"},
]


def check_dependencies():
    """检查依赖库"""
    missing = []
    try:
        from ultralytics import YOLO
    except ImportError:
        missing.append("ultralytics")

    try:
        import matplotlib
    except ImportError:
        missing.append("matplotlib")

    if missing:
        print("[ERROR] 缺少必要的依赖库:")
        for lib in missing:
            print(f"  - {lib}")
        print(f"\n请运行: python -m pip install {' '.join(missing)}")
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
        print("[提示] 如需使用增强数据，请先运行: python 03_src/train/augment.py")
        return str(base_yaml)
    else:
        print("[ERROR] 找不到数据集配置文件!")
        print("请先运行数据准备脚本: python 03_src/preprocess/02_convert_yolo.py")
        sys.exit(1)


def train_model(data_yaml, model_cfg):
    """训练单个模型"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print(f"  开始训练: {model_cfg['name']}")
    print("=" * 60)
    print(f"  预训练权重 : {model_cfg['pretrained']}")
    print(f"  实验名称   : {model_cfg['experiment']}")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch Size : {BATCH}")
    print(f"  Image Size : {IMGSZ}")
    print(f"  Device     : CUDA:{DEVICE}")
    print(f"  Workers    : {WORKERS}")
    print("=" * 60 + "\n")

    model = YOLO(model_cfg["pretrained"])

    results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
        project=str(LOGS_DIR),
        name=model_cfg["experiment"],
        exist_ok=True,
        patience=10,
        save=True,
        save_period=-1,
        val=True,
        plots=True,
        verbose=True,
    )

    return model, results


def evaluate_model(model, model_cfg):
    """评估模型并收集指标"""
    print(f"\n[INFO] 评估 {model_cfg['name']}...")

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
        "name": model_cfg["name"],
        "experiment": model_cfg["experiment"],
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
    }

    # 模型信息
    best_weight = LOGS_DIR / model_cfg["experiment"] / "weights" / "best.pt"
    if best_weight.exists():
        result["weight_path"] = str(best_weight)
        result["model_size_mb"] = best_weight.stat().st_size / (1024 * 1024)
    else:
        result["weight_path"] = "N/A"
        result["model_size_mb"] = 0

    # 参数量
    try:
        info = model.info()
        if isinstance(info, dict):
            result["params"] = info.get("parameters", 0)
            result["gflops"] = info.get("GFLOPs", 0)
        else:
            result["params"] = sum(p.numel() for p in model.model.parameters())
            result["gflops"] = 0
    except Exception:
        result["params"] = 0
        result["gflops"] = 0

    # FPS 测试
    import numpy as np
    print(f"  FPS 测试中...")

    # Warmup
    dummy = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for _ in range(20):
        model.predict(dummy, imgsz=IMGSZ, device=DEVICE, verbose=False)

    # 测试
    times = []
    for _ in range(100):
        img = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        model.predict(img, imgsz=IMGSZ, device=DEVICE, verbose=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    avg_time = sum(times) / len(times)
    result["fps"] = 1.0 / avg_time
    result["latency_ms"] = avg_time * 1000

    return result


def generate_comparison_table(results):
    """生成对比表格"""
    lines = []
    lines.append("=" * 80)
    lines.append("  模型对比报告 — YOLOv8n vs YOLOv8s")
    lines.append("=" * 80)
    lines.append(f"  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  训练参数: epochs={EPOCHS}, batch={BATCH}, imgsz={IMGSZ}, workers={WORKERS}")
    lines.append("")

    # 表头
    header = f"  {'指标':<20s}"
    for r in results:
        header += f" {r['name']:>15s}"
    lines.append(header)
    lines.append("  " + "-" * (20 + 15 * len(results)))

    # 各项指标
    metrics_list = [
        ("mAP@0.5",       "map50",     ".4f"),
        ("mAP@0.5:0.95",  "map50_95",  ".4f"),
        ("Precision",      "precision", ".4f"),
        ("Recall",         "recall",    ".4f"),
        ("参数量",         "params",    "d"),
        ("模型大小 (MB)",  "model_size_mb", ".2f"),
        ("推理延迟 (ms)",  "latency_ms",    ".2f"),
        ("FPS",            "fps",           ".1f"),
    ]

    for label, key, fmt in metrics_list:
        row = f"  {label:<20s}"
        for r in results:
            val = r.get(key, 0)
            if fmt == "d":
                row += f" {val:>15,d}"
            else:
                row += f" {val:>15{fmt}}"
        lines.append(row)

    lines.append("")

    # 找出最优模型
    best_map = max(results, key=lambda x: x["map50"])
    best_fps = max(results, key=lambda x: x["fps"])
    smallest = min(results, key=lambda x: x["model_size_mb"])

    lines.append(f"  最高 mAP@0.5  : {best_map['name']} ({best_map['map50']:.4f})")
    lines.append(f"  最高 FPS      : {best_fps['name']} ({best_fps['fps']:.1f})")
    lines.append(f"  最小模型      : {smallest['name']} ({smallest['model_size_mb']:.2f} MB)")
    lines.append("")

    # 推荐
    lines.append("  [推荐]")
    if best_map["name"] == smallest["name"]:
        lines.append(f"  {best_map['name']} 在精度和模型大小上综合最优")
    else:
        lines.append(f"  - 追求精度: 选择 {best_map['name']}")
        lines.append(f"  - 追求速度/轻量: 选择 {smallest['name']}")

    lines.append("")
    lines.append("=" * 80)

    return "\n".join(lines)


def plot_comparison(results):
    """生成对比柱状图"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[WARN] matplotlib 未安装，跳过图表生成")
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    names = [r["name"] for r in results]
    x = np.arange(len(names))
    width = 0.35

    # 图1: mAP 对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("YOLOv8n vs YOLOv8s Model Comparison", fontsize=16, fontweight="bold")

    # mAP
    ax = axes[0, 0]
    map50 = [r["map50"] for r in results]
    map5095 = [r["map50_95"] for r in results]
    bars1 = ax.bar(x - width/2, map50, width, label="mAP@0.5", color="#4C72B0")
    bars2 = ax.bar(x + width/2, map5095, width, label="mAP@0.5:0.95", color="#DD8452")
    ax.set_ylabel("mAP")
    ax.set_title("mAP Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.set_ylim(0, 1.0)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    # 参数量
    ax = axes[0, 1]
    params = [r["params"] / 1e6 for r in results]  # 百万
    colors = ["#4C72B0", "#55A868"]
    bars = ax.bar(x, params, color=colors[:len(results)])
    ax.set_ylabel("Parameters (M)")
    ax.set_title("Model Parameters")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}M", ha="center", va="bottom", fontsize=9)

    # 模型大小
    ax = axes[1, 0]
    sizes = [r["model_size_mb"] for r in results]
    bars = ax.bar(x, sizes, color=["#C44E52", "#8172B2"][:len(results)])
    ax.set_ylabel("Size (MB)")
    ax.set_title("Model Size")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}MB", ha="center", va="bottom", fontsize=9)

    # FPS
    ax = axes[1, 1]
    fps = [r["fps"] for r in results]
    bars = ax.bar(x, fps, color=["#64B5CD", "#CCB974"][:len(results)])
    ax.set_ylabel("FPS")
    ax.set_title("Inference Speed")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    chart_path = REPORTS_DIR / "model_comparison.png"
    fig.savefig(str(chart_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[INFO] 对比图已保存: {chart_path}")


def save_report(report_text):
    """保存对比报告"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "model_comparison.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"[INFO] 对比报告已保存: {report_path}")


def copy_best_weights(results):
    """复制最优模型的权重"""
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    best_result = max(results, key=lambda x: x["map50"])
    best_src = Path(best_result["weight_path"])
    if best_src.exists():
        dst_name = f"best_{best_result['experiment']}.pt"
        shutil.copy2(best_src, WEIGHTS_DIR / dst_name)
        print(f"[INFO] 最优模型权重已复制: {WEIGHTS_DIR / dst_name}")

        # 同时更新 best.pt
        shutil.copy2(best_src, WEIGHTS_DIR / "best.pt")
        print(f"[INFO] best.pt 已更新")


def main():
    print("\n" + "=" * 60)
    print("  模型对比训练脚本 — Phase 2")
    print("  YOLOv8n vs YOLOv8s")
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

    # 4. 依次训练和评估每个模型
    all_results = []
    for model_cfg in MODELS:
        model, train_results = train_model(data_yaml, model_cfg)
        eval_result = evaluate_model(model, model_cfg)
        all_results.append(eval_result)

        print(f"\n[INFO] {model_cfg['name']} 结果:")
        print(f"  mAP@0.5     : {eval_result['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {eval_result['map50_95']:.4f}")
        print(f"  FPS         : {eval_result['fps']:.1f}")
        print(f"  模型大小    : {eval_result['model_size_mb']:.2f} MB")

    # 5. 生成对比表格
    print("\n")
    report_text = generate_comparison_table(all_results)
    print(report_text)

    # 6. 保存报告
    save_report(report_text)

    # 7. 生成对比图
    print("\n[INFO] 生成对比图表...")
    plot_comparison(all_results)

    # 8. 复制最优权重
    copy_best_weights(all_results)

    print(f"\n[DONE] 模型对比完成!")
    print(f"  对比报告: {REPORTS_DIR / 'model_comparison.txt'}")
    print(f"  对比图表: {REPORTS_DIR / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
