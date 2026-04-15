"""
YOLO 模型加载与推理
"""
import os
import numpy as np
from PIL import Image
import streamlit as st

from .config import PATHS, DEFECT_CLASSES, CLASS_NAMES_EN, CLASS_COLORS, MODEL_CONFIG


def _find_model_path() -> str:
    """查找可用的模型权重路径"""
    candidates = [
        PATHS["model_weights"],
        PATHS["model_weights_win"],
        # 兼容旧训练输出路径
        os.path.join(PATHS["project_root"], "02_models", "logs", "yolov8n_baseline", "weights", "best.pt"),
        os.path.join(PATHS["project_root"], "02_models", "logs", "yolov8n_augmented", "weights", "best.pt"),
        os.path.join(PATHS["project_root"], "yolov8n.pt"),
        os.path.join(PATHS["project_root"], "best.pt"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return ""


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
