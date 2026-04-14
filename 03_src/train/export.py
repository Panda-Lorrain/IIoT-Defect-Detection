#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
export.py — 模型导出脚本
加载训练好的 best.pt 权重，导出 ONNX 格式，
打印模型大小对比（PyTorch vs ONNX）。

用法：
    python 03_src/train/export.py
"""

import sys
import shutil
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

WEIGHTS_DIR  = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR     = PROJECT_ROOT / "02_models" / "logs"
BEST_WEIGHT  = WEIGHTS_DIR / "best.pt"

IMGSZ = 640


def check_dependencies():
    """检查依赖库"""
    missing = []
    try:
        from ultralytics import YOLO
    except ImportError:
        missing.append("ultralytics")

    try:
        import onnx
    except ImportError:
        missing.append("onnx")

    if missing:
        print("[ERROR] 缺少必要的依赖库:")
        for lib in missing:
            print(f"  - {lib}")
        print(f"\n请运行: python -m pip install {' '.join(missing)}")
        sys.exit(1)

    print("[INFO] 依赖库检查通过")


def find_best_weight():
    """查找最佳权重文件"""
    if BEST_WEIGHT.exists():
        return str(BEST_WEIGHT)

    # 从训练日志中查找
    candidates = sorted(LOGS_DIR.glob("*/weights/best.pt"))
    if candidates:
        print(f"[INFO] 从训练日志中找到权重: {candidates[-1]}")
        return str(candidates[-1])

    print("[ERROR] 找不到训练好的权重文件!")
    print(f"  预期路径: {BEST_WEIGHT}")
    print("请先运行训练脚本: python 03_src/train/train.py")
    sys.exit(1)


def export_onnx(weight_path: str):
    """导出 ONNX 格式"""
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("  模型导出 — PyTorch -> ONNX")
    print("=" * 60)
    print(f"  输入权重  : {weight_path}")
    print(f"  Image Size: {IMGSZ}")
    print(f"  导出格式  : ONNX")
    print("=" * 60 + "\n")

    model = YOLO(weight_path)

    # 导出 ONNX
    print("[INFO] 正在导出 ONNX...")
    export_path = model.export(
        format="onnx",
        imgsz=IMGSZ,
        simplify=True,     # 简化模型
        dynamic=False,     # 固定输入尺寸
        opset=12,
    )

    print(f"[INFO] ONNX 导出成功: {export_path}")
    return str(export_path)


def compare_model_sizes(pt_path: str, onnx_path: str):
    """对比模型大小"""
    pt_file = Path(pt_path)
    onnx_file = Path(onnx_path)

    pt_size = pt_file.stat().st_size / (1024 * 1024)
    onnx_size = onnx_file.stat().st_size / (1024 * 1024)
    compression_ratio = (1 - onnx_size / pt_size) * 100 if pt_size > 0 else 0

    print("\n" + "=" * 60)
    print("  模型大小对比")
    print("=" * 60)
    print(f"  PyTorch (.pt)  : {pt_size:.2f} MB")
    print(f"  ONNX (.onnx)   : {onnx_size:.2f} MB")
    if compression_ratio > 0:
        print(f"  压缩率         : {compression_ratio:.1f}% (更小)")
    else:
        print(f"  大小变化       : +{abs(compression_ratio):.1f}%")
    print("=" * 60)

    return pt_size, onnx_size


def copy_to_weights_dir(onnx_path: str):
    """将 ONNX 文件复制到 02_models/weights/"""
    src = Path(onnx_path)
    dst = WEIGHTS_DIR / "best.onnx"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"\n[INFO] ONNX 文件已复制: {dst}")

    return str(dst)


def generate_export_report(pt_path, pt_size, onnx_path, onnx_size):
    """生成导出报告"""
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("  模型导出报告")
    report_lines.append("=" * 60)
    report_lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    report_lines.append(f"  PyTorch 模型:")
    report_lines.append(f"    路径: {pt_path}")
    report_lines.append(f"    大小: {pt_size:.2f} MB")
    report_lines.append("")
    report_lines.append(f"  ONNX 模型:")
    report_lines.append(f"    路径: {onnx_path}")
    report_lines.append(f"    大小: {onnx_size:.2f} MB")
    report_lines.append("")
    compression = (1 - onnx_size / pt_size) * 100 if pt_size > 0 else 0
    report_lines.append(f"  压缩率: {compression:.1f}%")
    report_lines.append(f"  Image Size: {IMGSZ}")
    report_lines.append("=" * 60)

    report_text = "\n".join(report_lines)

    reports_dir = PROJECT_ROOT / "06_outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "export_report.txt"
    report_file.write_text(report_text, encoding="utf-8")
    print(f"[INFO] 导出报告已保存: {report_file}")

    return report_text


def main():
    print("\n" + "=" * 60)
    print("  模型导出脚本 — Phase 2")
    print("  PyTorch -> ONNX")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  项目根目录: {PROJECT_ROOT}")
    print("=" * 60 + "\n")

    # 1. 检查依赖
    check_dependencies()

    # 2. 查找权重
    weight_path = find_best_weight()
    print(f"[INFO] 加载权重: {weight_path}")

    # 3. 导出 ONNX
    onnx_path = export_onnx(weight_path)

    # 4. 复制到权重目录
    final_onnx = copy_to_weights_dir(onnx_path)

    # 5. 对比大小
    pt_size, onnx_size = compare_model_sizes(weight_path, final_onnx)

    # 6. 生成报告
    generate_export_report(weight_path, pt_size, final_onnx, onnx_size)

    print(f"\n[DONE] 模型导出完成!")
    print(f"  PyTorch: {weight_path}")
    print(f"  ONNX   : {final_onnx}")
    print(f"\n下一步: 运行推理速度测试")
    print(f"  python 03_src/train/benchmark.py")


if __name__ == "__main__":
    main()
