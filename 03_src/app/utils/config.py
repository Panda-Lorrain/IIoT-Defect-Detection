"""
全局配置 - 工业表面缺陷智能检测系统
"""
import os

# ── 路径配置 ──────────────────────────────────────────────
# 项目根目录（Windows 和 WSL 兼容）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# Windows 路径（供模型加载等使用）
WIN_PROJECT_ROOT = "E:/IIoT_Competition"

PATHS = {
    "project_root": _PROJECT_ROOT,
    "model_weights": os.path.join(_PROJECT_ROOT, "02_models", "weights", "best.pt"),
    "model_weights_win": os.path.join(WIN_PROJECT_ROOT, "02_models", "weights", "best.pt"),
    # 训练日志目录（包含所有实验子目录）
    "training_logs_dir": os.path.join(_PROJECT_ROOT, "02_models", "logs"),
    "training_logs_dir_win": os.path.join(WIN_PROJECT_ROOT, "02_models", "logs"),
    # 当前默认实验（可配置，留空则自动选择 mAP 最高的）
    "default_experiment": os.environ.get("IIOT_DEFAULT_EXPERIMENT", ""),
    # 兼容旧引用：training_log 指向具体实验的 results.csv（动态解析）
    "training_log": os.path.join(_PROJECT_ROOT, "02_models", "logs", "yolov8n_baseline", "results.csv"),
    "val_images": os.path.join(_PROJECT_ROOT, "01_data", "processed", "images", "val"),
    "dataset_config": os.path.join(_PROJECT_ROOT, "02_models", "configs", "dataset.yaml"),
}

# ── 缺陷类别 ──────────────────────────────────────────────
DEFECT_CLASSES = {
    0: {"en": "crazing",          "zh": "龟裂",     "color": "#ff6b6b"},
    1: {"en": "inclusion",        "zh": "夹杂",     "color": "#ffd93d"},
    2: {"en": "patches",          "zh": "斑块",     "color": "#6bcb77"},
    3: {"en": "pitted_surface",   "zh": "凹坑",     "color": "#4d96ff"},
    4: {"en": "rolled_in_scale",  "zh": "氧化铁皮", "color": "#ff922b"},
    5: {"en": "scratches",        "zh": "划痕",     "color": "#cc5de8"},
}

CLASS_NAMES_EN = [v["en"] for v in DEFECT_CLASSES.values()]
CLASS_NAMES_ZH = [v["zh"] for v in DEFECT_CLASSES.values()]
CLASS_COLORS = [v["color"] for v in DEFECT_CLASSES.values()]

# ── 颜色方案 ──────────────────────────────────────────────
COLORS = {
    "bg_dark":      "#0e1117",
    "bg_card":      "#1a1a2e",
    "bg_card_alt":  "#16213e",
    "industrial_blue": "#00d4ff",
    "alert_orange":    "#ff6b35",
    "success_green":   "#00ff88",
    "text_primary":    "#e0e0e0",
    "text_secondary":  "#a0a0a0",
    "danger_red":      "#ff4757",
    "warning_yellow":  "#ffa502",
}

# 告警级别颜色
ALERT_COLORS = {
    "一般": "#ffa502",
    "严重": "#ff6b35",
    "紧急": "#ff4757",
}

# ── 页面配置 ──────────────────────────────────────────────
PAGE_CONFIG = {
    "page_title": "工业缺陷智能检测系统",
    "page_icon": "🏭",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

PAGES = {
    "dashboard":  {"title": "📊 首页仪表盘",   "icon": "📊"},
    "detection":  {"title": "🔍 智能检测",     "icon": "🔍"},
    "analytics":  {"title": "📈 数据看板",     "icon": "📈"},
    "alerts":     {"title": "🚨 告警中心",     "icon": "🚨"},
    "model_info": {"title": "🤖 模型信息",     "icon": "🤖"},
    "deploy":     {"title": "📡 边缘部署",     "icon": "📡"},
}

# ── 模型配置 ──────────────────────────────────────────────
MODEL_CONFIG = {
    "model_name": "YOLOv8n",
    "input_size": 640,
    "conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "num_classes": 6,
}
