"""
页面2: 智能检测
"""
import streamlit as st
from PIL import Image
import io
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES, MODEL_CONFIG
from utils.styles import render_section_title, render_metric_card
from utils.model_loader import load_model, predict, draw_detections, is_model_available


def show():
    """渲染智能检测页面"""
    st.title("🔍 智能检测")
    st.markdown("---")

    # 模型状态
    model = load_model()
    model_ok = model is not None

    status_text = "✅ 模型已加载" if model_ok else "⚠️ 模拟推理模式（模型未找到）"
    st.info(f"推理引擎状态: {status_text}")

    # ── 参数设置 ──
    col_param1, col_param2 = st.columns(2)
    with col_param1:
        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.1, max_value=0.9,
            value=MODEL_CONFIG["conf_threshold"],
            step=0.05,
            help="低于此阈值的检测结果将被过滤"
        )
    with col_param2:
        iou_threshold = st.slider(
            "IoU 阈值 (NMS)",
            min_value=0.1, max_value=0.9,
            value=MODEL_CONFIG["iou_threshold"],
            step=0.05,
            help="非极大值抑制的 IoU 阈值"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    render_section_title("图片上传", "支持 JPG / PNG 格式，可批量上传")

    # ── 文件上传 ──
    uploaded_files = st.file_uploader(
        "选择检测图片",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="支持同时上传多张图片进行批量检测",
    )

    if uploaded_files:
        st.markdown(f"**已上传 {len(uploaded_files)} 张图片**")

        for idx, uploaded_file in enumerate(uploaded_files):
            st.markdown(f"---")
            image = Image.open(uploaded_file).convert("RGB")

            col_img, col_result = st.columns([1, 1])

            with col_img:
                st.markdown(f"**原图: {uploaded_file.name}**")
                st.image(image, use_container_width=True)

            with col_result:
                # 推理
                with st.spinner("正在检测..."):
                    detections = predict(image, model=model, conf=conf_threshold)

                if detections:
                    # 绘制检测框
                    result_img = draw_detections(image, detections)
                    st.markdown(f"**检测结果: 发现 {len(detections)} 处缺陷**")
                    st.image(result_img, use_container_width=True)

                    # 检测详情表格
                    st.markdown("**检测详情:**")
                    for i, det in enumerate(detections):
                        color_dot = f'<span style="color:{det["color"]}; font-size:18px;">●</span>'
                        st.markdown(
                            f'{color_dot} **{det["class_name_zh"]}** ({det["class_name"]}) '
                            f'— 置信度: **{det["confidence"]:.1%}** '
                            f'— 位置: [{det["bbox"][0]:.0f}, {det["bbox"][1]:.0f}, '
                            f'{det["bbox"][2]:.0f}, {det["bbox"][3]:.0f}]',
                            unsafe_allow_html=True,
                        )

                    # 下载按钮
                    buf = io.BytesIO()
                    result_img.save(buf, format="PNG")
                    buf.seek(0)
                    st.download_button(
                        label=f"📥 下载检测结果 ({uploaded_file.name})",
                        data=buf,
                        file_name=f"detected_{uploaded_file.name}",
                        mime="image/png",
                    )
                else:
                    st.success("✅ 未检测到缺陷 — 该样本判定为正常")
    else:
        # 使用示例图片提示
        st.markdown("### 📸 使用示例图片")
        sample_dir = os.path.join(
            os.path.dirname(__file__), "..", "..", "..",
            "01_data", "processed", "images", "val"
        )
        if os.path.isdir(sample_dir):
            import random
            samples = [f for f in os.listdir(sample_dir) if f.endswith((".jpg", ".png"))]
            if samples and st.button("🎲 随机加载一张测试图片"):
                sample_file = random.choice(samples)
                sample_path = os.path.join(sample_dir, sample_file)
                image = Image.open(sample_path).convert("RGB")

                st.session_state["sample_image"] = image
                st.session_state["sample_name"] = sample_file

            if "sample_image" in st.session_state:
                img = st.session_state["sample_image"]
                name = st.session_state["sample_name"]

                col_img, col_result = st.columns([1, 1])
                with col_img:
                    st.markdown(f"**示例图片: {name}**")
                    st.image(img, use_container_width=True)

                with col_result:
                    with st.spinner("正在检测..."):
                        detections = predict(img, model=model, conf=conf_threshold)
                    if detections:
                        result_img = draw_detections(img, detections)
                        st.markdown(f"**检测结果: {len(detections)} 处缺陷**")
                        st.image(result_img, use_container_width=True)

                        for det in detections:
                            color_dot = f'<span style="color:{det["color"]}; font-size:18px;">●</span>'
                            st.markdown(
                                f'{color_dot} **{det["class_name_zh"]}** — {det["confidence"]:.1%}',
                                unsafe_allow_html=True,
                            )

                        buf = io.BytesIO()
                        result_img.save(buf, format="PNG")
                        buf.seek(0)
                        st.download_button(
                            "📥 下载检测结果",
                            data=buf,
                            file_name=f"detected_{name}",
                            mime="image/png",
                        )
                    else:
                        st.success("✅ 未检测到缺陷")
        else:
            st.warning("测试图片目录不存在，请上传图片进行检测。")
