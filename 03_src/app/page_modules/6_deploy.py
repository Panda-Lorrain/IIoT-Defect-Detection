"""
页面6: 边缘部署模拟 — 模拟工业产线实时检测
改进：使用 session_state 管理「检测模式」状态，点击开始直接进入检测模式，
帧数选择和执行按钮始终可见，placeholder 实时更新画面/图表/日志。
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

# ── 常量 ──────────────────────────────────────────────
_DELAY_MAP = {"快速 (0.3s)": 0.3, "正常 (0.6s)": 0.6, "慢速 (1.2s)": 1.2}
_DEFECT_ZH = [v["zh"] for v in DEFECT_CLASSES.values()]
_DEFECT_COLORS = [v["color"] for v in DEFECT_CLASSES.values()]
_STATUS_COLORS_MAP = {
    "待处理": "#ff4757", "已确认": "#ffa502", "已修复": "#00ff88",
    "正常": "#00ff88", "缺陷": "#ff6b35",
}


def _init_session():
    """初始化 session_state（仅首次调用）"""
    defaults = {
        "deploy_total": 0,
        "deploy_defects": 0,
        "deploy_alerts": 0,
        "deploy_log": [],
        "deploy_running": False,
        "deploy_finished_msg": "",
        # 每类缺陷累计计数
        "deploy_class_counts": {zh: 0 for zh in _DEFECT_ZH},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_session():
    """重置所有部署状态"""
    st.session_state.deploy_total = 0
    st.session_state.deploy_defects = 0
    st.session_state.deploy_alerts = 0
    st.session_state.deploy_log = []
    st.session_state.deploy_running = False
    st.session_state.deploy_finished_msg = ""
    st.session_state.deploy_class_counts = {zh: 0 for zh in _DEFECT_ZH}


def _build_defect_chart():
    """构建实时缺陷统计柱状图"""
    counts = st.session_state.deploy_class_counts
    fig = go.Figure(go.Bar(
        x=_DEFECT_ZH,
        y=[counts.get(zh, 0) for zh in _DEFECT_ZH],
        marker_color=_DEFECT_COLORS,
        marker_line_color="#2a2a4a",
        marker_line_width=1,
        text=[counts.get(zh, 0) for zh in _DEFECT_ZH],
        textposition="outside",
        textfont=dict(color="#e0e0e0", size=13),
    ))
    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text_primary"], size=13),
        xaxis=dict(title="缺陷类型", gridcolor="#2a2a4a", linecolor="#2a2a4a"),
        yaxis=dict(title="累计数量", gridcolor="#2a2a4a", linecolor="#2a2a4a", dtick=1),
        height=320,
        margin=dict(t=30, b=50, l=50, r=20),
        bargap=0.35,
    )
    return fig


def _build_log_df(log_list):
    """构建日志 DataFrame（最近 N 条）"""
    if not log_list:
        return None
    recent = log_list[-30:]
    df = pd.DataFrame(recent)
    return df


def _get_val_images():
    """获取验证图片列表"""
    val_dir = PATHS["val_images"]
    if not os.path.isdir(val_dir):
        return None, val_dir
    files = [f for f in os.listdir(val_dir) if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp"))]
    return files if files else None, val_dir


def _check_alert(detections):
    """检查检测结果是否触发告警"""
    for det in detections:
        if det["confidence"] < 0.5 or det["class_name"] in ("crazing", "rolled_in_scale"):
            return True
    return False


def _update_class_counts(detections):
    """更新各缺陷类型累计计数"""
    for det in detections:
        zh = det["class_name_zh"]
        if zh in st.session_state.deploy_class_counts:
            st.session_state.deploy_class_counts[zh] += 1


# ══════════════════════════════════════════════════════
#  主页面
# ══════════════════════════════════════════════════════
def show():
    """渲染边缘部署模拟页面"""
    st.title("📡 边缘部署模拟")
    st.markdown("---")

    # ── 说明 ──
    st.markdown("""
    模拟工业产线摄像头实时视频流检测场景。系统从测试图片集中随机抽取图片，
    模拟逐帧检测过程，检测到缺陷时自动触发告警。
    """)

    _init_session()

    # ── 控制面板 ──
    render_section_title("控制面板", "调整模拟参数后点击「开始检测」")

    col_speed, col_conf, col_btns = st.columns([1, 1, 1.5])
    with col_speed:
        speed = st.selectbox(
            "检测速度",
            options=list(_DELAY_MAP.keys()),
            index=1,
            key="deploy_speed",
        )
    with col_conf:
        conf = st.slider(
            "置信度阈值",
            min_value=0.1, max_value=0.9,
            value=0.25, step=0.05,
            key="deploy_conf",
        )
    with col_btns:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            btn_start = st.button("▶️ 开始检测", type="primary", use_container_width=True, key="btn_start")
        with col_b2:
            btn_stop = st.button("⏹️ 停止", use_container_width=True, key="btn_stop")
        with col_b3:
            btn_reset = st.button("🔄 重置", use_container_width=True, key="btn_reset")

    # ── 按钮处理 ──
    if btn_reset:
        _reset_session()
        st.rerun()

    if btn_start:
        st.session_state.deploy_running = True
        st.session_state.deploy_finished_msg = ""
        st.rerun()

    if btn_stop:
        st.session_state.deploy_running = False
        st.rerun()

    # ── 实时统计卡片 ──
    st.markdown("<br>", unsafe_allow_html=True)
    total = st.session_state.deploy_total
    defects = st.session_state.deploy_defects
    alerts = st.session_state.deploy_alerts
    defect_rate = (defects / max(total, 1)) * 100

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        render_metric_card("已检测", f"{total}", "blue")
    with col_s2:
        render_metric_card("缺陷数", f"{defects}", "orange")
    with col_s3:
        rate_color = "red" if defect_rate > 30 else ("orange" if defect_rate > 10 else "green")
        render_metric_card("缺陷率", f"{defect_rate:.1f}%", rate_color)
    with col_s4:
        render_metric_card("告警数", f"{alerts}", "red")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 两列：实时画面 + 图表 ──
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

    # ── 加载模型和图片 ──
    model = load_model()
    image_files, val_dir = _get_val_images()

    # ── 状态指示 ──
    if st.session_state.deploy_running:
        status_html = f"""
        <div style="
            background: #00d4ff15;
            border: 1px solid #00d4ff44;
            border-radius: 10px;
            padding: 12px 20px;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 10px;
        ">
            <span style="font-size:20px;">🟢</span>
            <span style="color:#00d4ff; font-weight:600; font-size:15px;">检测模式已激活</span>
            <span style="color:{COLORS['text_secondary']}; font-size:13px; margin-left:12px;">
                — 选择帧数后点击「执行」开始逐帧检测
            </span>
        </div>
        """
        st.markdown(status_html, unsafe_allow_html=True)

    # ── 检测模式：帧数选择 + 执行按钮 ──
    if st.session_state.deploy_running:
        if image_files is None:
            st.warning(f"测试图片目录不存在或为空: {val_dir}")
            st.session_state.deploy_running = False
            return

        col_frames, col_exec, _ = st.columns([1, 1, 2])
        with col_frames:
            n_frames = st.number_input(
                "连续检测帧数",
                min_value=1,
                max_value=50,
                value=5,
                key="deploy_n_frames",
            )
        with col_exec:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            exec_btn = st.button("🚀 执行检测", type="primary", use_container_width=True, key="btn_exec_deploy")

        if exec_btn:
            delay = _DELAY_MAP.get(speed, 0.6)

            # 先渲染已有数据
            if total > 0:
                chart_placeholder.plotly_chart(_build_defect_chart(), use_container_width=True)
                log_df = _build_log_df(st.session_state.deploy_log)
                if log_df is not None:
                    log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)

            # 进度条
            progress_bar = st.progress(0, text="准备检测...")

            for i in range(n_frames):
                # 随机选图
                fname = random.choice(image_files)
                img_path = os.path.join(val_dir, fname)
                with Image.open(img_path) as img:
                    image = img.convert("RGB")

                # 推理
                detections = predict(image, model=model, conf=conf)
                n_det = len(detections)

                # 更新统计
                st.session_state.deploy_total += 1
                if n_det > 0:
                    st.session_state.deploy_defects += 1
                    _update_class_counts(detections)

                # 告警检查
                is_alert = _check_alert(detections)
                if is_alert:
                    st.session_state.deploy_alerts += 1

                # 日志
                detail_parts = []
                for d in detections:
                    detail_parts.append(f"{d['class_name_zh']}({d['confidence']:.0%})")
                log_entry = {
                    "帧号": st.session_state.deploy_total,
                    "文件": fname,
                    "缺陷数": n_det,
                    "状态": "🚨 告警" if is_alert else "✅ 正常",
                    "检测详情": ", ".join(detail_parts) if detail_parts else "无缺陷",
                }
                st.session_state.deploy_log.append(log_entry)

                # 更新画面
                if n_det > 0:
                    result_img = draw_detections(image, detections)
                    view_placeholder.image(
                        result_img,
                        caption=f"帧 {st.session_state.deploy_total}: {fname} — 检测到 {n_det} 处缺陷",
                        use_container_width=True,
                    )
                    st.session_state["deploy_last_img"] = result_img
                    st.session_state["deploy_last_caption"] = f"最近一帧: {fname}"
                else:
                    view_placeholder.image(
                        image,
                        caption=f"帧 {st.session_state.deploy_total}: {fname} — 正常",
                        use_container_width=True,
                    )
                    st.session_state["deploy_last_img"] = image
                    st.session_state["deploy_last_caption"] = f"最近一帧: {fname}"

                # 更新图表
                chart_placeholder.plotly_chart(_build_defect_chart(), use_container_width=True)

                # 更新日志
                log_df = _build_log_df(st.session_state.deploy_log)
                if log_df is not None:
                    log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)

                # 更新进度
                pct = (i + 1) / n_frames
                progress_bar.progress(pct, text=f"检测中... {i+1}/{n_frames}")

                # 延迟（模拟产线速度）
                if i < n_frames - 1:
                    time.sleep(delay)

            progress_bar.empty()
            st.session_state.deploy_finished_msg = (
                f"✅ 完成 {n_frames} 帧检测！"
                f" 累计检测 {st.session_state.deploy_total} 帧，"
                f" 发现 {st.session_state.deploy_defects} 处缺陷，"
                f" 触发 {st.session_state.deploy_alerts} 次告警。"
            )

    # ── 完成提示 ──
    if st.session_state.deploy_finished_msg:
        st.success(st.session_state.deploy_finished_msg)

    # ── 非运行状态：显示已有数据或初始提示 ──
    if not st.session_state.deploy_running:
        if total > 0:
            # 显示缓存的最后一帧画面（无需重新推理）
            if "deploy_last_img" in st.session_state:
                caption = st.session_state.get("deploy_last_caption", "最近一帧")
                view_placeholder.image(st.session_state["deploy_last_img"], caption=caption, use_container_width=True)
            elif st.session_state.deploy_log:
                last_log = st.session_state.deploy_log[-1]
                fname = last_log["文件"]
                img_path = os.path.join(val_dir, fname)
                if os.path.isfile(img_path):
                    with Image.open(img_path) as img:
                        view_placeholder.image(img.convert("RGB"), caption=f"最近一帧: {fname}", use_container_width=True)

            # 显示已有图表
            chart_placeholder.plotly_chart(_build_defect_chart(), use_container_width=True)

            # 显示日志
            log_df = _build_log_df(st.session_state.deploy_log)
            if log_df is not None:
                log_placeholder.dataframe(log_df, use_container_width=True, hide_index=True)
        else:
            # 完全初始状态
            # 显示一张示意图
            if image_files is not None:
                sample_path = os.path.join(val_dir, image_files[0])
                if os.path.isfile(sample_path):
                    with Image.open(sample_path) as img:
                        sample_img = img.convert("RGB")
                    view_placeholder.image(
                        sample_img,
                        caption="📷 产线示例画面 — 点击「开始检测」启动模拟",
                        use_container_width=True,
                    )
            else:
                view_placeholder.info(
                    "📷 产线画面\n\n"
                    f"测试图片目录: {val_dir}\n\n"
                    "请确保图片目录存在且包含图片文件。"
                )

            # 空图表
            empty_counts = {zh: 0 for zh in _DEFECT_ZH}
            fig = go.Figure(go.Bar(
                x=_DEFECT_ZH,
                y=[0]*6,
                marker_color=_DEFECT_COLORS,
                marker_line_color="#2a2a4a",
            ))
            fig.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_secondary"], size=13),
                xaxis=dict(title="缺陷类型", gridcolor="#2a2a4a"),
                yaxis=dict(title="数量", gridcolor="#2a2a4a", dtick=1),
                height=320,
                margin=dict(t=30, b=50, l=50, r=20),
                bargap=0.35,
            )
            chart_placeholder.plotly_chart(fig, use_container_width=True)

            log_placeholder.info("暂无日志记录。点击上方「开始检测」启动边缘部署模拟。")
