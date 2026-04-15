"""
页面2: 智能检测 — 工业表面缺陷检测系统
完整图片上传 / 推理 / 展示 / 下载流程
"""
import streamlit as st
from PIL import Image
import io
import os
import random
import time

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import COLORS, DEFECT_CLASSES, MODEL_CONFIG, PATHS
from utils.styles import render_section_title, render_metric_card
from utils.model_loader import load_model, predict, draw_detections, is_model_available


# ── 辅助函数 ──────────────────────────────────────────────

def _render_detection_detail(detections: list):
    """渲染检测详情列表：彩色圆点 + 粗体中文名 + 置信度"""
    if not detections:
        return
    for i, det in enumerate(detections):
        color_dot = (
            f'<span style="color:{det["color"]}; font-size:20px;">●</span>'
        )
        st.markdown(
            f'{color_dot} &nbsp;<b>{det["class_name_zh"]}</b>'
            f'&nbsp;({det["class_name"]})'
            f'&nbsp;&nbsp;—&nbsp;&nbsp;置信度: <b>{det["confidence"]:.1%}</b>'
            f'&nbsp;&nbsp;—&nbsp;&nbsp;'
            f'位置: [{det["bbox"][0]:.0f}, {det["bbox"][1]:.0f}, '
            f'{det["bbox"][2]:.0f}, {det["bbox"][3]:.0f}]',
            unsafe_allow_html=True,
        )


def _render_result_panel(image: Image.Image, detections: list, filename: str,
                         download_key: str):
    """渲染右列：检测结果图 + 详情 + 下载按钮"""
    if detections:
        result_img = draw_detections(image, detections)
        st.markdown(
            f'<div style="color:{COLORS["alert_orange"]}; font-weight:700;">'
            f'检测结果: 发现 <span style="font-size:1.3em;">{len(detections)}</span>'
            f' 处缺陷</div>',
            unsafe_allow_html=True,
        )
        st.image(result_img, use_container_width=True)

        # 缺陷统计
        class_counts = {}
        for d in detections:
            name = d["class_name_zh"]
            class_counts[name] = class_counts.get(name, 0) + 1
        summary = "  ".join(
            f'<span style="color:{COLORS["industrial_blue"]}">■</span> {k}: {v}'
            for k, v in class_counts.items()
        )
        st.markdown(summary, unsafe_allow_html=True)

        # 检测详情
        st.markdown("**检测详情:**")
        _render_detection_detail(detections)

        # 下载按钮
        buf = io.BytesIO()
        result_img.save(buf, format="PNG")
        buf.seek(0)
        st.download_button(
            label=f"📥 下载检测结果 ({filename})",
            data=buf,
            file_name=f"detected_{filename}",
            mime="image/png",
            key=download_key,
        )
    else:
        st.markdown(
            f'<div style="background:{COLORS["success_green"]}22; '
            f'border-left:4px solid {COLORS["success_green"]}; '
            f'padding:12px 16px; border-radius:8px; '
            f'color:{COLORS["success_green"]}; font-weight:600;">'
            f'✅ 未检测到缺陷 — 该样本判定为正常</div>',
            unsafe_allow_html=True,
        )


def _do_inference(image: Image.Image, model, conf: float) -> list:
    """执行推理，带 spinner 动画"""
    with st.spinner("🔍 正在检测..."):
        # 模拟真实推理的短暂延迟（模拟模式时更明显）
        time.sleep(0.15)
        detections = predict(image, model=model, conf=conf)
    return detections


# ── 主页面 ──────────────────────────────────────────────

def show():
    """渲染智能检测页面"""
    st.title("🔍 智能检测")
    st.markdown("---")

    # ── 1. 模型状态卡片 ──
    model = load_model()
    model_ok = model is not None

    cols_status = st.columns([1, 1, 1])
    if model_ok:
        with cols_status[0]:
            render_metric_card("推理引擎", "YOLOv8 · 已加载", "green")
        with cols_status[1]:
            render_metric_card("输入尺寸", f"{MODEL_CONFIG['input_size']}×{MODEL_CONFIG['input_size']}", "blue")
        with cols_status[2]:
            render_metric_card("检测类别", f"{MODEL_CONFIG['num_classes']} 类缺陷", "orange")
    else:
        with cols_status[0]:
            render_metric_card("推理引擎", "模拟模式", "orange")
        with cols_status[1]:
            render_metric_card("说明", "未找到模型权重", "red")
        with cols_status[2]:
            render_metric_card("检测类别", f"{MODEL_CONFIG['num_classes']} 类缺陷", "blue")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2. 参数设置 ──
    render_section_title("参数设置", "调整检测阈值以控制灵敏度")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.05, max_value=0.95,
            value=MODEL_CONFIG["conf_threshold"],
            step=0.05,
            help="低于此阈值的检测结果将被过滤",
        )
    with col_p2:
        iou_threshold = st.slider(
            "IoU 阈值 (NMS)",
            min_value=0.05, max_value=0.95,
            value=MODEL_CONFIG["iou_threshold"],
            step=0.05,
            help="非极大值抑制的 IoU 阈值，用于去除重叠框",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 3. 文件上传区 ──
    render_section_title("图片上传", "支持 JPG / PNG 格式，可批量上传多张图片")

    uploaded_files = st.file_uploader(
        "选择检测图片",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="detection_uploader",
        help="支持同时上传多张图片进行批量检测",
    )

    # ── 4. 处理上传的图片 ──
    if uploaded_files:
        st.markdown(
            f'<div style="background:{COLORS["bg_card"]}; padding:10px 16px; '
            f'border-radius:8px; border-left:4px solid {COLORS["industrial_blue"]}; '
            f'color:{COLORS["text_primary"]}; font-weight:600;">'
            f'📋 已上传 <span style="color:{COLORS["industrial_blue"]}; '
            f'font-size:1.2em;">{len(uploaded_files)}</span> 张图片，开始检测...</div>',
            unsafe_allow_html=True,
        )

        for idx, uploaded_file in enumerate(uploaded_files):
            st.markdown("---")
            image = Image.open(uploaded_file).convert("RGB")

            col_img, col_result = st.columns([1, 1])

            with col_img:
                st.markdown(
                    f'<div style="color:{COLORS["text_secondary"]}; '
                    f'font-size:13px; margin-bottom:4px;">'
                    f'#{idx + 1} 原始图片</div>'
                    f'<div style="font-weight:600; margin-bottom:8px;">'
                    f'{uploaded_file.name}</div>',
                    unsafe_allow_html=True,
                )
                st.image(image, use_container_width=True)

                # 图片信息
                w, h = image.size
                st.caption(f"尺寸: {w} × {h} px")

            with col_result:
                detections = _do_inference(image, model, conf_threshold)
                _render_result_panel(
                    image, detections, uploaded_file.name,
                    download_key=f"dl_upload_{idx}_{uploaded_file.name}",
                )

    # ── 5. 示例图片区（无上传文件时显示） ──
    else:
        st.markdown("<br>", unsafe_allow_html=True)
        render_section_title("示例图片", "从验证集中随机加载图片进行检测体验")

        val_dir = PATHS.get("val_images", "")
        sample_dir_exists = val_dir and os.path.isdir(val_dir)

        if sample_dir_exists:
            sample_files = [
                f for f in os.listdir(val_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        else:
            sample_files = []

        if not sample_files:
            st.warning(
                "⚠️ 验证集图片目录为空或不存在，请直接上传图片进行检测。"
            )
            return

        # 示例图片操作区
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 3])
        with btn_col1:
            load_sample = st.button(
                "🎲 随机加载",
                key="btn_random_sample",
                help="从验证集中随机选择一张图片",
            )
        with btn_col2:
            load_batch = st.button(
                "📋 加载5张",
                key="btn_batch_sample",
                help="从验证集中随机选择5张图片",
            )

        # 按钮点击：选择新样本并存入 session_state
        if load_sample:
            chosen = random.sample(sample_files, 1)
            st.session_state["sample_names"] = chosen
            st.session_state.pop("sample_results", None)  # 清除旧缓存结果

        if load_batch:
            n = min(5, len(sample_files))
            chosen = random.sample(sample_files, n)
            st.session_state["sample_names"] = chosen
            st.session_state.pop("sample_results", None)

        # 如果有示例图片，显示并推理
        sample_names = st.session_state.get("sample_names", [])
        if not sample_names:
            st.info("👆 点击上方按钮加载示例图片")
            return

        st.markdown(
            f'<div style="background:{COLORS["bg_card"]}; padding:10px 16px; '
            f'border-radius:8px; border-left:4px solid {COLORS["success_green"]}; '
            f'color:{COLORS["text_primary"]}; font-weight:600;">'
            f'已加载 <span style="color:{COLORS["success_green"]}; '
            f'font-size:1.2em;">{len(sample_names)}</span> 张示例图片</div>',
            unsafe_allow_html=True,
        )

        for idx, sample_name in enumerate(sample_names):
            st.markdown("---")
            sample_path = os.path.join(val_dir, sample_name)

            # 从磁盘读取图片
            try:
                image = Image.open(sample_path).convert("RGB")
            except Exception as e:
                st.error(f"无法读取 {sample_name}: {e}")
                continue

            col_img, col_result = st.columns([1, 1])

            with col_img:
                st.markdown(
                    f'<div style="color:{COLORS["text_secondary"]}; '
                    f'font-size:13px; margin-bottom:4px;">'
                    f'#{idx + 1} 示例图片</div>'
                    f'<div style="font-weight:600; margin-bottom:8px;">'
                    f'{sample_name}</div>',
                    unsafe_allow_html=True,
                )
                st.image(image, use_container_width=True)
                w, h = image.size
                st.caption(f"尺寸: {w} × {h} px")

            with col_result:
                # 使用缓存的 key 来避免重复推理（仅当参数不变时）
                cache_key = f"sample_result_{sample_name}_{conf_threshold}"
                if cache_key in st.session_state:
                    detections = st.session_state[cache_key]
                else:
                    detections = _do_inference(image, model, conf_threshold)
                    st.session_state[cache_key] = detections

                _render_result_panel(
                    image, detections, sample_name,
                    download_key=f"dl_sample_{idx}_{sample_name}",
                )
