"""Phase 2: Train YOLOv8n on augmented dataset (6000 images)"""
import sys
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(r"E:\IIoT_Competition")
DATASET_YAML = PROJECT_ROOT / "01_data" / "augmented" / "dataset_augmented.yaml"
MODEL_NAME = "yolov8n_augmented"
LOG_DIR = PROJECT_ROOT / "02_models" / "logs" / MODEL_NAME

def main():
    print("=" * 60)
    print("  Phase 2: Training YOLOv8n on augmented dataset (6000 imgs)")
    print("=" * 60)

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(DATASET_YAML),
        epochs=80,
        imgsz=640,
        batch=16,
        workers=0,
        project=str(LOG_DIR.parent),
        name=MODEL_NAME,
        exist_ok=True,
        seed=42,
        # Augmentation already applied, use mild online aug
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,
        degrees=5.0,
        translate=0.05,
        scale=0.3,
        fliplr=0.3,
        mosaic=0.5,
        mixup=0.0,
        # Training params
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=5,
        patience=20,
        save=True,
        save_period=10,
        val=True,
        plots=True,
    )

    print("\n" + "=" * 60)
    print("  Training complete!")
    print("=" * 60)

    # Evaluate
    best_weights = LOG_DIR / "weights" / "best.pt"
    if best_weights.exists():
        model = YOLO(str(best_weights))
        metrics = model.val(data=str(DATASET_YAML), workers=0)
        print(f"\nmAP@0.5:       {metrics.box.map50:.4f}")
        print(f"mAP@0.5:0.95:  {metrics.box.map:.4f}")
        for i, name in enumerate(model.names.values()):
            print(f"  {name}: AP@0.5 = {metrics.box.ap50[i]:.4f}")

if __name__ == "__main__":
    main()
