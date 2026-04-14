"""
页面6: 边缘部署模拟 — 模拟工业产线实时检测
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from PIL import Image
import os
import random
import time

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES, PATHS
from utils.styles import render_section_title, render_metric_card
from utils.model_loader import load_model, predict, draw_detections


def show():
    """渲染边缘部署模拟页面"""
    st.title("📡 边缘部署模拟")
    st.markdown("---")

    # ── 说明 ──
    st.markdown("""
    模拟工业产线摄像头实时视频流检测场景。系统从测试图片集中随机抽取图片，
    模拟逐帧检测过程，检测到缺陷时自动触发告警。
    """)

    # ── 初始化 session_state ──
    if "deploy_total" not in st.session_state:
        st.session_state.deploy_total = 0
        st.session_state.deploy_defects = 0
        st.session_state.deploy_alerts = 0
        st.session_state.deploy_log = []
        st.session_state.deploy_running = False

    # ── 控制面板 ──
    render_section_title("控制面板", "调整模拟参数")

    col_speed, col_conf, col_btn = st.columns([1, 1, 1])
    with col_speed:
        speed = st.selectbox("检测速度", ["快速 (0.5s)", "正常 (1.0s)", "慢速 (2.0s)"], index=1)
        delay_map = {"快速 (0.5s)": 0.5, "正常 (1.0s)": 1.0, "慢速 (2.0s)": 2.0}
        delay = delay_map[speed]

    with col_conf:
        conf = st.slider("置信度阈值", 0.1, 0.9, 0.25, 0.05)

    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            start = st.button("▶️ 开始", type="primary", use_container_width=True)
        with col_b2:
            stop = st.button("⏹️ 停止", use_container_width=True)
        with col_b3:
            reset = st.button("🔄 重置", use_container_width=True)

    if reset:
        st.session_state.deploy_total = 0
        st.session_state.deploy_defects = 0
        st.session_state.deploy_alerts = 0
        st.session_state.deploy_log = []
        st.session_state.deploy_running = False
        st.rerun()

    # ── 实时统计卡片 ──
    st.markdown("<br>", unsafe_allow_html=True)
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    defect_rate = (st.session_state.deploy_defects / max(st.session_state.deploy_total, 1)) * 100

    with col_s1:
        render_metric_card("已检测", f"{st.session_state.deploy_total}", "blue")
    with col_s2:
        render_metric_card("缺陷数", f"{st.session_state.deploy_defects}", "orange")
    with col_s3:
        render_metric_card("缺陷率", f"{defect_rate:.1f}%", "red" if defect_rate > 30 else "orange")
    with col_s4:
        render_metric_card("告警数", f"{st.session_state.deploy_alerts}", "red")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 产线可视化 ──
    col_view, col_chart = st.columns([1, 1])

    with col_view:
        render_section_title("实时检测画面", "模拟摄像头画面")
        view_placeholder = st.empty()

    with col_chart:
        render_section_title("实时缺陷统计", "各类缺陷累计数量")
        chart_placeholder = st.empty()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 检测日志 ──
    render_section_title("检测日志", "最近的检测记录")
    log_placeholder = st.empty()

    # ── 加载模型和测试图片 ──
    model = load_model()
    val_dir = PATHS["val_images"]

    if not os.path.isdir(val_dir):
        st.warning(f"测试图片目录不存在: {val_dir}")
        return

    image_files = [f for f in os.listdir(val_dir) if f.endswith((".jpg", ".png", ".jpeg"))]
    if not image_files:
        st.warning("测试图片目录为空")
        return

    # ── 执行模拟检测 ──
    if start:
        st.session_state.deploy_running = True

    if stop:
        st.session_state.deploy_running = False

    if st.session_state.deploy_running:
        n_frames = st.number_input("连续检测帧数", min_value=1, max_value=100, value=5, key="n_frames")

        if st.button("🚀 执行检测", key="run_deploy"):
            progress = st.progress(0, text="检测中...")

            for i in range(n_frames):
                # 随机选一张图片
                fname = random.choice(image_files)
                img_path = os.path.join(val_dir, fname)
                image = Image.open(img_path).convert("RGB")

                # 推理
                detections = predict(image, model=model, conf=conf)

                # 更新统计
                st.session_state.deploy_total += 1
                n_det = len(detections)
                if n_det > 0:
                    st.session_state.deploy_defects += 1

                # 检查是否需要告警
                is_alert = False
                for det in detections:
                    if det["confidence"] < 0.5 or det["class_name"] in ("crazing", "rolled_in_scale"):
                        is_alert = True
                        break

                if is_alert:
                    st.session_state.deploy_alerts += 1

                # 添加日志
                log_entry = {
                    "frame": st.session_state.deploy_total,
                    "file": fname,
                    "defects": n_det,
                    "alert": "🚨" if is_alert else "✅",
                    "details": ", ".join([f"{d['class_name_zh']}({d['confidence']:.0%})" for d in detections]) if detections else "正常"
                }
                st.session_state.deploy_log.append(log_entry)

                # 更新画面
                if detections:
                    result_img = draw_detections(image, detections)
                    view_placeholder.image(result_img, caption=f"帧 {st.session_state.deploy_total}: {fname}", use_container_width=True)
                else:
                    view_placeholder.image(image, caption=f"帧 {st.session_state.deploy_total}: {fname} — 正常", use_container_width=True)

                # 更新图表 — 各类缺陷累计
                defect_counts = {v["zh"]: 0 for v in DEFECT_CLASSES.values()}
                for log in st.session_state.deploy_log:
                    if log["alert"] == "🚨":
                        for det_text in log["details"].split(", "):
                            for cls_info in DEFECT_CLASSES.values():
                                if cls_info["zh"] in det_text:
                                    defect_counts[cls_info["zh"]] += 1

                fig = go.Figure(go.Bar(
                    x=list(defect_counts.keys()),
                    y=list(defect_counts.values()),
                    marker_color=[DEFECT_CLASSES[i]["color"] for i in range(6)],
                ))
                fig.update_layout(
                    paper_bgcolor=COLORS["bg_card"],
                    plot_bgcolor=COLORS["bg_card"],
                    font=dict(color=COLORS["text_primary"], size=13),
                    xaxis=dict(gridcolor="#2a2a4a"),
                    yaxis=dict(title="数量", gridcolor="#2a2a4a"),
                    height=300,
                    margin=dict(t=20, b=40, l=50, r=20),
                )
                chart_placeholder.plotly_chart(fig, use_container_width=True)

                # 更新日志
                recent_log = st.session_state.deploy_log[-20:]
                log_df = pd.DataFrame(recent_log)
                log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)

                progress.progress((i + 1) / n_frames, text=f"检测中... {i+1}/{n_frames}")
                time.sleep(delay * 0.3)  # 缩短延迟避免太慢

            progress.empty()
            st.session_state.deploy_running = False
            st.success(f"✅ 完成 {n_frames} 帧检测!")

    else:
        # 未运行时显示初始状态
        view_placeholder.info("👆 点击「开始」然后「执行检测」启动模拟")

        # 显示已有的图表
        if st.session_state.deploy_log:
            defect_counts = {v["zh"]: 0 for v in DEFECT_CLASSES.values()}
            for log in st.session_state.deploy_log:
                if log["alert"] == "🚨":
                    for det_text in log["details"].split(", "):
                        for cls_info in DEFECT_CLASSES.values():
                            if cls_info["zh"] in det_text:
                                defect_counts[cls_info["zh"]] += 1

            fig = go.Figure(go.Bar(
                x=list(defect_counts.keys()),
                y=list(defect_counts.values()),
                marker_color=[DEFECT_CLASSES[i]["color"] for i in range(6)],
            ))
            fig.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                height=300,
                margin=dict(t=20, b=40, l=50, r=20),
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True)

            recent_log = st.session_state.deploy_log[-20:]
            log_df = pd.DataFrame(recent_log)
            log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)
        else:
            chart_placeholder.info("暂无检测数据")
            log_placeholder.info("暂无日志记录")
