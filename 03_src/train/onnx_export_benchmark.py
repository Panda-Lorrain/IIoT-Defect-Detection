"""ONNX导出 + 推理速度Benchmark"""
import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"E:\IIoT_Competition")
WEIGHTS_DIR = PROJECT / "02_models" / "weights"
ONNX_DIR = PROJECT / "02_models" / "onnx"
DATA_YAML = PROJECT / "02_models" / "configs" / "dataset.yaml"

def export_onnx():
    """导出最优模型为ONNX"""
    best_pt = WEIGHTS_DIR / "best.pt"
    if not best_pt.exists():
        print("[ERROR] best.pt 不存在!")
        return

    print("加载 best.pt ...")
    model = YOLO(str(best_pt))
    
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    
    print("导出 ONNX (opset=12, dynamic batch)...")
    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        opset=12,
        simplify=True,
        dynamic=True,
        batch=1,
    )
    print(f"ONNX 已保存: {onnx_path}")
    return onnx_path

def benchmark():
    """推理速度测试"""
    best_pt = WEIGHTS_DIR / "best.pt"
    model = YOLO(str(best_pt))
    
    imgsz = 640
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    
    # GPU warmup
    print("\nGPU warmup (20 iterations)...")
    for _ in range(20):
        model.predict(dummy, imgsz=imgsz, verbose=False)
    
    # GPU benchmark
    print("GPU benchmark (100 iterations)...")
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, verbose=False)
        times.append(time.perf_counter() - t0)
    
    avg = sum(times) / len(times)
    print(f"\n=== GPU Benchmark ===")
    print(f"  Average latency: {avg*1000:.2f} ms")
    print(f"  FPS: {1/avg:.1f}")
    print(f"  Min: {min(times)*1000:.2f} ms, Max: {max(times)*1000:.2f} ms")
    
    # ONNX benchmark
    onnx_files = list(ONNX_DIR.glob("*.onnx"))
    if onnx_files:
        import onnxruntime as ort
        print(f"\n=== ONNX Runtime Benchmark ===")
        for onnx_path in onnx_files:
            session = ort.InferenceSession(str(onnx_path))
            input_name = session.get_inputs()[0].name
            input_shape = session.get_inputs()[0].shape
            
            # Prepare input
            h, w = input_shape[-2], input_shape[-1]
            dummy_input = np.random.randn(1, 3, h, w).astype(np.float32)
            
            # Warmup
            for _ in range(10):
                session.run(None, {input_name: dummy_input})
            
            # Benchmark
            onnx_times = []
            for _ in range(100):
                t0 = time.perf_counter()
                session.run(None, {input_name: dummy_input})
                onnx_times.append(time.perf_counter() - t0)
            
            avg_onnx = sum(onnx_times) / len(onnx_times)
            print(f"  {onnx_path.name}: {avg_onnx*1000:.2f} ms, FPS: {1/avg_onnx:.1f}")

if __name__ == "__main__":
    print("=" * 60)
    print("  ONNX 导出 + Benchmark")
    print("=" * 60)
    
    onnx_path = export_onnx()
    benchmark()
    
    print("\n[DONE]")
