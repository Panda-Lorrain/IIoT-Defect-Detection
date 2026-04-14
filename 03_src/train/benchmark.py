#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
benchmark.py — 推理速度测试脚本
加载 PyTorch 和 ONNX 模型，在验证集上测试推理速度：
  - PyTorch FPS
  - ONNX FPS
  - 单张推理延迟 (ms)

warmup 50 次，测试 200 次。

用法：
    python 03_src/train/benchmark.py
"""

import sys
import time
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

WEIGHTS_DIR    = PROJECT_ROOT / "02_models" / "weights"
LOGS_DIR       = PROJECT_ROOT / "02_models" / "logs"
VAL_IMAGE_DIR  = PROJECT_ROOT / "01_data" / "processed" / "images" / "val"
REPORTS_DIR    = PROJECT_ROOT / "06_outputs" / "reports"

BEST_PT    = WEIGHTS_DIR / "best.pt"
BEST_ONNX  = WEIGHTS_DIR / "best.onnx"

IMGSZ      = 640
DEVICE     = 0
WARMUP     = 50
NUM_TESTS  = 200


def check_dependencies():
    """检查依赖库"""
    missing = []
    try:
        from ultralytics import YOLO
    except ImportError:
        missing.append("ultralytics")

    try:
        import numpy
    except ImportError:
        missing.append("numpy")

    try:
        import onnxruntime
    except ImportError:
        missing.append("onnxruntime")

    if missing:
        print("[ERROR] 缺少必要的依赖库:")
        for lib in missing:
            print(f"  - {lib}")
        print(f"\n请运行: python -m pip install {' '.join(missing)}")
        print("\n注意: onnxruntime-gpu 可替换 onnxruntime 以获得 GPU 加速")
        sys.exit(1)

    print("[INFO] 依赖库检查通过")


def find_pt_weight():
    """查找 PyTorch 权重"""
    if BEST_PT.exists():
        return str(BEST_PT)

    candidates = sorted(LOGS_DIR.glob("*/weights/best.pt"))
    if candidates:
        return str(candidates[-1])

    print("[ERROR] 找不到 PyTorch 权重文件!")
    print(f"  预期路径: {BEST_PT}")
    print("请先运行训练脚本: python 03_src/train/train.py")
    sys.exit(1)


def find_onnx_weight():
    """查找 ONNX 权重"""
    if BEST_ONNX.exists():
        return str(BEST_ONNX)

    print("[WARN] 找不到 ONNX 权重文件!")
    print(f"  预期路径: {BEST_ONNX}")
    print("请先运行导出脚本: python 03_src/train/export.py")
    return None


def get_val_images(max_count=10):
    """从验证集获取测试图片"""
    if not VAL_IMAGE_DIR.exists():
        # 尝试增强数据目录
        alt_dir = PROJECT_ROOT / "01_data" / "augmented" / "images" / "val"
        if alt_dir.exists():
            return get_images_from_dir(alt_dir, max_count)
        print(f"[ERROR] 验证集目录不存在: {VAL_IMAGE_DIR}")
        sys.exit(1)

    return get_images_from_dir(VAL_IMAGE_DIR, max_count)


def get_images_from_dir(img_dir, max_count):
    """从目录获取图片"""
    import numpy as np
    import cv2

    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = [p for p in img_dir.iterdir() if p.suffix.lower() in extensions]

    if not all_files:
        print(f"[ERROR] 目录为空: {img_dir}")
        sys.exit(1)

    # 选取部分图片用于测试
    import random
    random.seed(42)
    selected = random.sample(all_files, min(max_count, len(all_files)))

    images = []
    for p in selected:
        img = cv2.imread(str(p))
        if img is not None:
            images.append(img)

    print(f"[INFO] 加载了 {len(images)} 张验证集图片")
    return images


def benchmark_pytorch(pt_path, test_images):
    """测试 PyTorch 模型推理速度"""
    from ultralytics import YOLO
    import numpy as np

    print("\n" + "=" * 60)
    print("  PyTorch 模型推理速度测试")
    print("=" * 60)

    model = YOLO(pt_path)
    model_name = "PyTorch"

    # Warmup
    print(f"[INFO] Warmup {WARMUP} 次...")
    dummy = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)
    for i in range(WARMUP):
        model.predict(dummy, imgsz=IMGSZ, device=DEVICE, verbose=False)
        if (i + 1) % 10 == 0:
            print(f"  Warmup {i+1}/{WARMUP}")

    # 正式测试
    print(f"[INFO] 测试 {NUM_TESTS} 次...")
    times = []

    for i in range(NUM_TESTS):
        # 轮流使用真实图片和随机图片
        if test_images and i % 3 == 0:
            img = test_images[i % len(test_images)]
        else:
            img = np.random.randint(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)

        t0 = time.perf_counter()
        model.predict(img, imgsz=IMGSZ, device=DEVICE, verbose=False)
        t1 = time.perf_counter()
        times.append(t1 - t0)

        if (i + 1) % 50 == 0:
            print(f"  测试 {i+1}/{NUM_TESTS}")

    # 统计
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    fps = 1.0 / avg_time

    print(f"\n  {model_name} 推理速度结果:")
    print(f"    平均延迟 : {avg_time * 1000:.2f} ms")
    print(f"    最小延迟 : {min_time * 1000:.2f} ms")
    print(f"    最大延迟 : {max_time * 1000:.2f} ms")
    print(f"    FPS      : {fps:.1f}")

    # 模型大小
    pt_size = Path(pt_path).stat().st_size / (1024 * 1024)
    print(f"    模型大小 : {pt_size:.2f} MB")

    return {
        "name": model_name,
        "avg_latency_ms": avg_time * 1000,
        "min_latency_ms": min_time * 1000,
        "max_latency_ms": max_time * 1000,
        "fps": fps,
        "model_size_mb": pt_size,
    }


def benchmark_onnx(onnx_path, test_images):
    """测试 ONNX 模型推理速度"""
    import numpy as np
    import onnxruntime as ort

    print("\n" + "=" * 60)
    print("  ONNX 模型推理速度测试")
    print("=" * 60)

    # 创建 ONNX Runtime session
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    print(f"[INFO] ONNX Runtime 可用 Providers: {available}")

    # 尝试 GPU，不行就用 CPU
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(onnx_path, session_options, providers=providers)
    actual_providers = session.get_providers()
    print(f"[INFO] 实际使用 Provider: {actual_providers[0]}")

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    print(f"[INFO] 输入名称: {input_name}")
    print(f"[INFO] 输入形状: {input_shape}")

    # Warmup
    print(f"[INFO] Warmup {WARMUP} 次...")
    batch_size = 1
    channels = 3
    dummy = np.random.rand(batch_size, channels, IMGSZ, IMGSZ).astype(np.float32)

    for i in range(WARMUP):
        session.run(None, {input_name: dummy})
        if (i + 1) % 10 == 0:
            print(f"  Warmup {i+1}/{WARMUP}")

    # 正式测试
    print(f"[INFO] 测试 {NUM_TESTS} 次...")
    times = []

    for i in range(NUM_TESTS):
        inp = np.random.rand(batch_size, channels, IMGSZ, IMGSZ).astype(np.float32)

        t0 = time.perf_counter()
        session.run(None, {input_name: inp})
        t1 = time.perf_counter()
        times.append(t1 - t0)

        if (i + 1) % 50 == 0:
            print(f"  测试 {i+1}/{NUM_TESTS}")

    # 统计
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    fps = 1.0 / avg_time

    model_name = f"ONNX ({actual_providers[0]})"
    print(f"\n  {model_name} 推理速度结果:")
    print(f"    平均延迟 : {avg_time * 1000:.2f} ms")
    print(f"    最小延迟 : {min_time * 1000:.2f} ms")
    print(f"    最大延迟 : {max_time * 1000:.2f} ms")
    print(f"    FPS      : {fps:.1f}")

    onnx_size = Path(onnx_path).stat().st_size / (1024 * 1024)
    print(f"    模型大小 : {onnx_size:.2f} MB")

    return {
        "name": model_name,
        "avg_latency_ms": avg_time * 1000,
        "min_latency_ms": min_time * 1000,
        "max_latency_ms": max_time * 1000,
        "fps": fps,
        "model_size_mb": onnx_size,
    }


def generate_benchmark_report(results):
    """生成 benchmark 报告"""
    lines = []
    lines.append("=" * 70)
    lines.append("  推理速度测试报告 (Benchmark)")
    lines.append("=" * 70)
    lines.append(f"  生成时间 : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  测试参数 : warmup={WARMUP}, tests={NUM_TESTS}, imgsz={IMGSZ}")
    lines.append("")

    # 对比表格
    lines.append("-" * 70)
    lines.append("  推理速度对比")
    lines.append("-" * 70)
    header = f"  {'指标':<20s}"
    for r in results:
        header += f" {r['name']:>20s}"
    lines.append(header)
    lines.append("  " + "-" * (20 + 20 * len(results)))

    metrics = [
        ("平均延迟 (ms)",     "avg_latency_ms", ".2f"),
        ("最小延迟 (ms)",     "min_latency_ms", ".2f"),
        ("最大延迟 (ms)",     "max_latency_ms", ".2f"),
        ("FPS",              "fps",            ".1f"),
        ("模型大小 (MB)",    "model_size_mb",  ".2f"),
    ]

    for label, key, fmt in metrics:
        row = f"  {label:<20s}"
        for r in results:
            row += f" {r[key]:>20{fmt}}"
        lines.append(row)

    lines.append("")

    # 加速比
    if len(results) >= 2:
        pt_fps = results[0]["fps"]
        onnx_fps = results[1]["fps"]
        if pt_fps > 0:
            speedup = onnx_fps / pt_fps
            lines.append(f"  ONNX vs PyTorch 加速比: {speedup:.2f}x")

        latency_diff = results[0]["avg_latency_ms"] - results[1]["avg_latency_ms"]
        if latency_diff > 0:
            lines.append(f"  延迟降低: {latency_diff:.2f} ms ({latency_diff / results[0]['avg_latency_ms'] * 100:.1f}%)")
        else:
            lines.append(f"  延迟变化: {latency_diff:.2f} ms")

    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


def main():
    print("\n" + "=" * 60)
    print("  推理速度测试脚本 — Phase 2")
    print("  PyTorch vs ONNX")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  项目根目录: {PROJECT_ROOT}")
    print(f"  Warmup: {WARMUP} 次")
    print(f"  测试: {NUM_TESTS} 次")
    print("=" * 60 + "\n")

    # 1. 检查依赖
    check_dependencies()

    # 2. 查找权重
    pt_path = find_pt_weight()
    onnx_path = find_onnx_weight()

    print(f"[INFO] PyTorch 权重: {pt_path}")
    if onnx_path:
        print(f"[INFO] ONNX 权重   : {onnx_path}")

    # 3. 获取验证集图片
    print("\n[INFO] 加载验证集图片...")
    test_images = get_val_images()

    # 4. 测试 PyTorch
    results = []
    pt_result = benchmark_pytorch(pt_path, test_images)
    results.append(pt_result)

    # 5. 测试 ONNX（如果存在）
    if onnx_path:
        onnx_result = benchmark_onnx(onnx_path, test_images)
        results.append(onnx_result)
    else:
        print("\n[SKIP] ONNX 模型未找到，跳过 ONNX 测试")
        print("  运行 python 03_src/train/export.py 导出 ONNX 模型")

    # 6. 生成报告
    print("\n")
    report_text = generate_benchmark_report(results)
    print(report_text)

    # 7. 保存报告
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "benchmark.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n[INFO] 报告已保存: {report_path}")

    print(f"\n[DONE] 推理速度测试完成!")


if __name__ == "__main__":
    main()
