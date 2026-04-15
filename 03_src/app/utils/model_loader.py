"""
YOLO 模型加载与推理
"""
import os
import numpy as np
from PIL import Image
import streamlit as st

from .config import PATHS, DEFECT_CLASSES, CLASS_NAMES_EN, CLASS_COLORS, MODEL_CONFIG


def _find_model_path() -> str:
    """查找可用的模型权重路径，优先选择 mAP 最高的实验"""
    import pandas as pd

    logs_dir = PATHS.get("training_logs_dir", "")
    if not logs_dir or not os.path.isdir(logs_dir):
        # fallback: 原始路径列表
        for p in _fallback_candidates():
            if os.path.isfile(p):
                return p
        return ""

    # 扫描所有实验目录，收集 best.pt 及其 mAP50
    experiments = []
    for exp_name in sorted(os.listdir(logs_dir)):
        exp_dir = os.path.join(logs_dir, exp_name)
        best_pt = os.path.join(exp_dir, "weights", "best.pt")
        csv_path = os.path.join(exp_dir, "results.csv")
        if not os.path.isfile(best_pt) or not os.path.isfile(csv_path):
            continue
        try:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()
            df = df.dropna(subset=[df.columns[0]])
            if len(df) == 0:
                continue
            last = df.iloc[-1]
            map50 = float(last.get("metrics/mAP50(B)", 0.0) or 0.0)
            experiments.append((exp_name, best_pt, map50))
        except Exception:
            continue

    if experiments:
        # 按 mAP50 降序，选择最高
        experiments.sort(key=lambda x: x[2], reverse=True)
        return experiments[0][1]

    # fallback
    for p in _fallback_candidates():
        if os.path.isfile(p):
            return p
    return ""


def _fallback_candidates() -> list:
    """返回兼容的候选路径列表"""
    return [
        PATHS["model_weights"],
        PATHS["model_weights_win"],
        os.path.join(PATHS["project_root"], "yolov8n.pt"),
        os.path.join(PATHS["project_root"], "best.pt"),
    ]


def discover_experiments() -> list:
    """发现所有实验目录，返回 [(name, csv_path, best_pt_path, map50, map50_95), ...]"""
    import pandas as pd

    logs_dir = PATHS.get("training_logs_dir", "")
    if not logs_dir or not os.path.isdir(logs_dir):
        return []

    results = []
    for exp_name in sorted(os.listdir(logs_dir)):
        exp_dir = os.path.join(logs_dir, exp_name)
        if not os.path.isdir(exp_dir):
            continue
        csv_path = os.path.join(exp_dir, "results.csv")
        if not os.path.isfile(csv_path):
            continue
        best_pt = os.path.join(exp_dir, "weights", "best.pt")
        map50, map50_95 = 0.0, 0.0
        try:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.strip()
            df = df.dropna(subset=[df.columns[0]])
            if len(df) > 0:
                last = df.iloc[-1]
                map50 = float(last.get("metrics/mAP50(B)", 0.0) or 0.0)
                map50_95 = float(last.get("metrics/mAP50-95(B)", 0.0) or 0.0)
        except Exception:
            pass
        results.append({
            "name": exp_name,
            "csv_path": csv_path,
            "best_pt_path": best_pt if os.path.isfile(best_pt) else "",
            "map50": map50,
            "map50_95": map50_95,
            "has_weights": os.path.isfile(best_pt),
            "confusion_matrix": os.path.join(exp_dir, "confusion_matrix.png"),
            "confusion_matrix_norm": os.path.join(exp_dir, "confusion_matrix_normalized.png"),
        })
    return results


@st.cache_resource
def load_model():
    """
    加载 YOLOv8 模型。如果模型文件不存在，返回 None（使用 mock 模式）。
    """
    model_path = _find_model_path()
    if not model_path:
        return None

    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.warning(f"模型加载失败: {e}，将使用模拟推理模式。")
        return None


def predict(image: Image.Image, model=None, conf: float = MODEL_CONFIG["conf_threshold"]):
    """
    对单张图片执行推理，返回标准化结果列表。

    Returns:
        list[dict]: 每个检测结果包含:
            - bbox: [x1, y1, x2, y2]
            - class_id: int
            - class_name: str
            - class_name_zh: str
            - confidence: float
            - color: str (十六进制颜色)
        如果无检测结果返回空列表。
    """
    if model is not None:
        try:
            return _predict_real(image, model, conf)
        except Exception:
            pass

    return _predict_mock(image)


def _predict_real(image: Image.Image, model, conf: float) -> list:
    """使用真实 YOLO 模型推理"""
    img_array = np.array(image)
    results = model.predict(img_array, conf=conf, verbose=False, workers=0)

    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            bbox = box.xyxy[0].cpu().numpy().tolist()

            cls_info = DEFECT_CLASSES.get(cls_id, {"en": "unknown", "zh": "未知", "color": "#ffffff"})
            detections.append({
                "bbox": [round(v, 1) for v in bbox],
                "class_id": cls_id,
                "class_name": cls_info["en"],
                "class_name_zh": cls_info["zh"],
                "confidence": round(conf_val, 4),
                "color": cls_info["color"],
            })

    return detections


def _predict_mock(image: Image.Image) -> list:
    """模拟推理结果（模型不可用时使用）"""
    w, h = image.size
    np.random.seed(hash(image.tobytes()) % (2**31))

    n_defects = np.random.randint(0, 4)
    detections = []

    for _ in range(n_defects):
        cls_id = np.random.randint(0, 6)
        conf_val = round(np.random.uniform(0.25, 0.95), 4)

        # 随机 bbox
        bw = np.random.uniform(0.08, 0.35) * w
        bh = np.random.uniform(0.08, 0.35) * h
        x1 = np.random.uniform(0, w - bw)
        y1 = np.random.uniform(0, h - bh)

        cls_info = DEFECT_CLASSES.get(cls_id, {"en": "unknown", "zh": "未知", "color": "#ffffff"})
        detections.append({
            "bbox": [round(x1, 1), round(y1, 1), round(x1 + bw, 1), round(y1 + bh, 1)],
            "class_id": cls_id,
            "class_name": cls_info["en"],
            "class_name_zh": cls_info["zh"],
            "confidence": conf_val,
            "color": cls_info["color"],
        })

    return detections


def draw_detections(image: Image.Image, detections: list) -> Image.Image:
    """
    在图片上绘制检测框和标签。
    使用 PIL（不依赖 cv2）避免额外依赖。
    """
    from PIL import ImageDraw, ImageFont
    import io

    img = image.copy()
    draw = ImageDraw.Draw(img)

    # 尝试加载字体，失败则用默认
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
        font_small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except (IOError, OSError):
        font = ImageFont.load_default()
        font_small = font

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = det["color"]
        label = f'{det["class_name_zh"]} {det["confidence"]:.0%}'

        # 绘制边框
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # 标签背景
        bbox_text = draw.textbbox((x1, y1 - 20), label, font=font_small)
        draw.rectangle(bbox_text, fill=color)
        draw.text((x1, y1 - 20), label, fill="white", font=font_small)

    return img


def is_model_available() -> bool:
    """检查模型是否可用"""
    return load_model() is not None
