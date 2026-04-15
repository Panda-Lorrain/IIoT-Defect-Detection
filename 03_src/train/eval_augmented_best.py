"""Evaluate augmented best.pt model"""
from ultralytics import YOLO
from pathlib import Path

PROJECT = Path(r"E:\IIoT_Competition")
BEST_WEIGHT = PROJECT / "02_models" / "logs" / "yolov8n_augmented" / "weights" / "best.pt"
DATA_YAML = PROJECT / "01_data" / "augmented" / "dataset_augmented.yaml"

print("Loading best.pt from augmented training...")
model = YOLO(str(BEST_WEIGHT))

metrics = model.val(data=str(DATA_YAML), workers=0, batch=16)

print(f"\nmAP@0.5:       {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95:  {metrics.box.map:.4f}")
print(f"Precision:     {metrics.box.mp:.4f}")
print(f"Recall:        {metrics.box.mr:.4f}")
print(f"\nPer-class:")
for i, name in enumerate(model.names.values()):
    print(f"  {name:20s}: AP@0.5 = {metrics.box.ap50[i]:.4f}, AP@0.5:0.95 = {metrics.box.ap[i]:.4f}")
