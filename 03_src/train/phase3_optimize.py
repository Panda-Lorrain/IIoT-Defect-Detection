"""
Phase 3: 针对 crazing 弱类优化训练
目标: mAP@0.5 >= 0.80
策略:
  1. YOLOv8s 长训练 150ep, lr=0.005 (更大模型+更长训练)
  2. YOLOv8n 长训练 150ep, lr=0.005 (基线模型+更长训练)
  3. YOLOv8s + 适度增强数据 150ep (更大模型+更多数据)
  4. 如果还没到0.80, 最后试 YOLOv8s + focal loss (通过hyp调参)
"""
import os
import sys
import time
import shutil
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"E:\IIoT_Competition")
DATASET_ORIG = str(PROJECT / "02_models" / "configs" / "dataset.yaml")
DATASET_AUG  = str(PROJECT / "01_data" / "augmented" / "dataset_augmented.yaml")
WEIGHTS_DIR  = PROJECT / "02_models" / "weights"
LOGS_DIR     = PROJECT / "02_models" / "logs"
REPORTS_DIR  = PROJECT / "06_outputs" / "reports"

results = []

def train_and_eval(name, desc, model_size, data, epochs, batch, lr, imgsz=640, augment_hyp=None):
    """Train a model and evaluate on validation set."""
    print(f"\n{'='*70}")
    print(f"  实验: {name}")
    print(f"  {desc}")
    print(f"  epochs={epochs}, batch={batch}, lr={lr}, imgsz={imgsz}")
    print(f"{'='*70}")
    
    log_dir = LOGS_DIR / name
    if log_dir.exists():
        shutil.rmtree(log_dir)
    
    # Load pretrained model
    if model_size == "n":
        model = YOLO("yolov8n.pt")
    else:
        model = YOLO("yolov8s.pt")
    
    # Train
    train_args = dict(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        lr0=lr,
        lrf=0.01,  # final LR = lr0 * lrf
        patience=30,  # early stop patience
        workers=0,
        project=str(LOGS_DIR),
        name=name,
        exist_ok=True,
        verbose=True,
        seed=42,
        val=True,
        save=True,
        save_period=20,  # save every 20 epochs
    )
    
    if augment_hyp:
        train_args.update(augment_hyp)
    
    start = time.time()
    model.train(**train_args)
    elapsed = time.time() - start
    
    # Evaluate best weights
    best_w = log_dir / "weights" / "best.pt"
    if not best_w.exists():
        best_w = log_dir / "weights" / "last.pt"
    
    eval_model = YOLO(str(best_w))
    metrics = eval_model.val(
        data=data,
        batch=batch,
        workers=0,
        imgsz=imgsz,
        verbose=True,
    )
    
    map50 = metrics.box.map50
    map5095 = metrics.box.map
    prec = metrics.box.mp
    rec = metrics.box.mr
    model_size_mb = best_w.stat().st_size / 1024 / 1024
    
    per_class = {}
    for i, cls_name in enumerate(metrics.names.values()):
        per_class[cls_name] = metrics.box.ap50[i]
    
    result = {
        "name": name,
        "desc": desc,
        "map50": map50,
        "map5095": map5095,
        "prec": prec,
        "rec": rec,
        "size_mb": model_size_mb,
        "time_min": elapsed / 60,
        "per_class": per_class,
    }
    results.append(result)
    
    print(f"\n  结果: mAP@0.5={map50:.4f}, mAP@0.5:0.95={map5095:.4f}")
    print(f"  Precision={prec:.4f}, Recall={rec:.4f}")
    for cls, ap in per_class.items():
        print(f"    {cls:20s}: {ap:.4f}")
    
    # Update best.pt if this is better
    best_current = WEIGHTS_DIR / "best.pt"
    if best_current.exists():
        from ultralytics import YOLO as _Y
        current_model = _Y(str(best_current))
        current_metrics = current_model.val(data=data, batch=batch, workers=0, imgsz=imgsz, verbose=False)
        current_map50 = current_metrics.box.map50
        if map50 > current_map50:
            shutil.copy2(best_w, best_current)
            print(f"  best.pt updated! ({current_map50:.4f} -> {map50:.4f})")
        else:
            print(f"  best.pt unchanged (current {current_map50:.4f} > this {map50:.4f})")
    else:
        shutil.copy2(best_w, best_current)
        print(f"  best.pt created with {map50:.4f}")
    
    return result


if __name__ == "__main__":
    os.chdir(PROJECT)
    
    # ======== 实验1: YOLOv8s 长训练 (更大模型, 原始数据) ========
    train_and_eval(
        name="yolov8s_long",
        desc="YOLOv8s 长训练 150ep, lr=0.005, 原始数据",
        model_size="s",
        data=DATASET_ORIG,
        epochs=150,
        batch=8,
        lr=0.005,
        imgsz=640,
    )
    
    # 检查是否已达到目标
    if results[-1]["map50"] >= 0.80:
        print("\n*** 已达到 mAP@0.5 >= 0.80 目标！跳过后续实验 ***")
    else:
        # ======== 实验2: YOLOv8n 长训练 (基线模型, 原始数据) ========
        train_and_eval(
            name="yolov8n_long",
            desc="YOLOv8n 长训练 150ep, lr=0.005, 原始数据",
            model_size="n",
            data=DATASET_ORIG,
            epochs=150,
            batch=16,
            lr=0.005,
            imgsz=640,
        )
    
    if results[-1]["map50"] >= 0.80:
        print("\n*** 已达到 mAP@0.5 >= 0.80 目标！跳过后续实验 ***")
    else:
        # ======== 实验3: YOLOv8s + 增强数据 ========
        train_and_eval(
            name="yolov8s_aug",
            desc="YOLOv8s 增强数据 150ep, lr=0.005",
            model_size="s",
            data=DATASET_AUG,
            epochs=150,
            batch=8,
            lr=0.005,
            imgsz=640,
        )
    
    if results[-1]["map50"] >= 0.80:
        print("\n*** 已达到 mAP@0.5 >= 0.80 目标！跳过后续实验 ***")
    else:
        # ======== 实验4: YOLOv8s + 关闭在线增强 (让模型看到原始图) ========
        train_and_eval(
            name="yolov8s_noaug",
            desc="YOLOv8s 关闭在线增强 150ep, lr=0.005",
            model_size="s",
            data=DATASET_ORIG,
            epochs=150,
            batch=8,
            lr=0.005,
            imgsz=640,
            augment_hyp={
                "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
                "degrees": 0.0, "translate": 0.0, "scale": 0.0,
                "shear": 0.0, "perspective": 0.0, "flipud": 0.0,
                "fliplr": 0.0, "mosaic": 0.0, "mixup": 0.0,
                "copy_paste": 0.0,
            },
        )
    
    # ======== 最终报告 ========
    print(f"\n{'='*70}")
    print(f"  Phase 3 优化训练报告 - {time.strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*70}")
    print(f"  共 {len(results)} 个实验\n")
    
    best_result = max(results, key=lambda x: x["map50"])
    
    for r in results:
        print(f"  {r['name']:25s}: mAP50={r['map50']:.4f}, mAP50-95={r['map5095']:.4f}, size={r['size_mb']:.1f}MB, time={r['time_min']:.1f}min")
        print(f"    Per-class: {', '.join(f'{k}={v:.3f}' for k,v in r['per_class'].items())}")
        print()
    
    print(f"  最优模型: {best_result['name']} (mAP@0.5 = {best_result['map50']:.4f})")
    print(f"  目标达成: {'是' if best_result['map50'] >= 0.80 else '否，继续优化'}")
    
    # Save report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "phase3_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{'='*70}\n")
        f.write(f"  Phase 3 优化训练报告 - {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"{'='*70}\n")
        f.write(f"  共 {len(results)} 个实验\n\n")
        for r in results:
            f.write(f"  {r['name']} ({r['desc']})\n")
            f.write(f"    mAP@0.5 = {r['map50']:.4f}\n")
            f.write(f"    mAP@0.5:0.95 = {r['map5095']:.4f}\n")
            f.write(f"    Precision = {r['prec']:.4f}\n")
            f.write(f"    Recall = {r['rec']:.4f}\n")
            f.write(f"    Model Size = {r['size_mb']:.1f} MB\n")
            f.write(f"    Time = {r['time_min']:.1f} min\n")
            f.write(f"    Per-class AP@0.5:\n")
            for cls, ap in r["per_class"].items():
                f.write(f"      {cls:20s}: {ap:.4f}\n")
            f.write("\n")
        f.write(f"\n  最优模型: {best_result['name']} (mAP@0.5 = {best_result['map50']:.4f})\n")
        f.write(f"  目标达成: {'是' if best_result['map50'] >= 0.80 else '否，继续优化'}\n")
    
    print(f"\n  报告已保存: {report_path}")
