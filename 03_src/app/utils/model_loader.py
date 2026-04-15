"""
YOLO 模型加载与推理
"""
import os
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from .config import PATHS, DEFECT_CLASSES, CLASS_NAMES_EN, CLASS_COLORS, MODEL_CONFIG


def _find_model_path() -> str:
    """查找可用的模型权重路径，优先选择 mAP 最高的实验"""
    logs_dir = PATHS.get("training_logs_dir", "")
    if not logs_dir or not os.path.isdir(logs_dir):
        # fallback: 候选路径列表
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
        os.path.join(PATHS["project_root"], "yolov8s.pt"),
        os.path.join(PATHS["project_root"], "yolov8n.pt"),
        os.path.join(PATHS["project_root"], "best.pt"),
    ]


def discover_experiments() -> list:
    """发现所有实验目录，返回实验信息列表"""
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
        except Exception as e:
            st.warning(f"推理异常，回退到模拟模式: {e}")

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
    # 使用确定性哈希，保证同一图片在不同进程中结果一致
    img_hash = int(hashlib.md5(image.tobytes()).hexdigest(), 16) % (2**31)
    np.random.seed(img_hash)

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

    img = image.copy()
    draw = ImageDraw.Draw(img)

    # 按优先级尝试加载字体：Windows 常见字体 → Linux 字体 → 默认
    font = None
    font_small = None
    font_candidates = [
        ("arial.ttf", 16), ("arialbd.ttf", 16),
        ("C:/Windows/Fonts/arial.ttf", 16),
        ("C:/Windows/Fonts/msyh.ttc", 16),
        ("DejaVuSans-Bold.ttf", 16),
    ]
    font_small_candidates = [
        ("arial.ttf", 13),
        ("C:/Windows/Fonts/arial.ttf", 13),
        ("C:/Windows/Fonts/msyh.ttc", 13),
        ("DejaVuSans.ttf", 13),
    ]
    for fname, size in font_candidates:
        try:
            font = ImageFont.truetype(fname, size)
            break
        except (IOError, OSError):
            continue
    for fname, size in font_small_candidates:
        try:
            font_small = ImageFont.truetype(fname, size)
            break
        except (IOError, OSError):
            continue

    if font is None:
        font = ImageFont.load_default(size=16)
    if font_small is None:
        font_small = ImageFont.load_default(size=13)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = det["color"]
        label = f'{det["class_name_zh"]} {det["confidence"]:.0%}'

        # 绘制边框
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # 标签位置：优先放在框上方，若超出图片则放在框内顶部
        label_y = max(0, y1 - 20)
        bbox_text = draw.textbbox((x1, label_y), label, font=font_small)
        draw.rectangle(bbox_text, fill=color)
        draw.text((x1, label_y), label, fill="white", font=font_small)

    return img


def is_model_available() -> bool:
    """检查模型是否可用"""
    return load_model() is not None


def get_active_model_path() -> str:
    """获取当前活跃模型路径（公开接口）"""
    return _find_model_path()
