"""
页面4: 告警中心
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, ALERT_COLORS, DEFECT_CLASSES
from utils.styles import render_section_title, render_metric_card
from utils.mock_data import generate_mock_data


def show():
    """渲染告警中心页面"""
    st.title("🚨 告警中心")
    st.markdown("---")

    df = generate_mock_data()

    # ── 告警规则说明 ──
    with st.expander("📋 告警规则说明", expanded=False):
        st.markdown("""
        **触发告警条件：**
        - 置信度 < 0.5（低置信度表示不确定性高）
        - 检测到 **龟裂 (crazing)** 或 **氧化铁皮 (rolled_in_scale)** 类型缺陷（高危缺陷）

        **告警分级：**
        - 🔴 **紧急**: 置信度 < 0.30 或检测到龟裂缺陷
        - 🟠 **严重**: 置信度 < 0.50
        - 🟡 **一般**: 高危缺陷类型但置信度 ≥ 0.50

        **处理状态：**
        - 待处理 → 已确认 → 已修复
        """)

    # ── 筛选 ──
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        level_filter = st.multiselect(
            "告警级别",
            options=["紧急", "严重", "一般"],
            default=["紧急", "严重", "一般"],
        )
    with col_f2:
        status_filter = st.multiselect(
            "处理状态",
            options=["待处理", "已确认", "已修复"],
            default=["待处理", "已确认", "已修复"],
        )
    with col_f3:
        defect_filter = st.multiselect(
            "缺陷类型",
            options=[v["zh"] for v in DEFECT_CLASSES.values()],
            default=[v["zh"] for v in DEFECT_CLASSES.values()],
        )

    # ── 告警数据 ──
    alert_df = df[df["is_alert"] == True].copy()

    # 应用筛选
    if level_filter:
        alert_df = alert_df[alert_df["alert_level"].isin(level_filter)]
    if status_filter:
        alert_df = alert_df[alert_df["status"].isin(status_filter)]
    if defect_filter:
        alert_df = alert_df[alert_df["defect_type_zh"].isin(defect_filter)]

    alert_df = alert_df.sort_values("timestamp", ascending=False)

    # ── 统计卡片 ──
    total_alerts = len(alert_df)
    urgent_count = len(alert_df[alert_df["alert_level"] == "紧急"])
    pending_count = len(alert_df[alert_df["status"] == "待处理"])
    fixed_count = len(alert_df[alert_df["status"] == "已修复"])

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("告警总数", f"{total_alerts}", "orange")
    with col2:
        render_metric_card("紧急告警", f"{urgent_count}", "red")
    with col3:
        render_metric_card("待处理", f"{pending_count}", "orange")
    with col4:
        render_metric_card("已修复", f"{fixed_count}", "green")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 告警级别分布 ──
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        render_section_title("告警级别分布", "")
        if total_alerts > 0:
            level_counts = alert_df["alert_level"].value_counts().reset_index()
            level_counts.columns = ["level", "count"]

            fig_donut = px.pie(
                level_counts,
                values="count",
                names="level",
                hole=0.55,
                color="level",
                color_discrete_map=ALERT_COLORS,
            )
            fig_donut.update_traces(
                textposition="inside",
                textinfo="percent+label+value",
                marker=dict(line=dict(color="#0e1117", width=2)),
            )
            fig_donut.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                margin=dict(t=20, b=20, l=20, r=20),
                height=320,
                showlegend=False,
            )
            st.plotly_chart(fig_donut, use_container_width=True)

    with col_chart2:
        render_section_title("处理状态统计", "")
        if total_alerts > 0:
            status_counts = alert_df["status"].value_counts().reset_index()
            status_counts.columns = ["status", "count"]

            status_colors = {"待处理": "#ff4757", "已确认": "#ffa502", "已修复": "#00ff88"}
            fig_status = px.bar(
                status_counts,
                x="status",
                y="count",
                color="status",
                color_discrete_map=status_colors,
                text="count",
            )
            fig_status.update_traces(textposition="outside", textfont_color=COLORS["text_primary"])
            fig_status.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                xaxis=dict(title="处理状态", gridcolor="#2a2a4a"),
                yaxis=dict(title="数量", gridcolor="#2a2a4a"),
                showlegend=False,
                height=320,
                margin=dict(t=20, b=40, l=50, r=20),
            )
            st.plotly_chart(fig_status, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 告警列表 ──
    render_section_title("告警记录", f"共 {total_alerts} 条告警")

    # 显示告警列表（用颜色区分）
    page_size = 20
    current_page = st.number_input("页码", min_value=1, max_value=max(1, (total_alerts // page_size) + 1), value=1)
    start_idx = (current_page - 1) * page_size
    page_alerts = alert_df.iloc[start_idx:start_idx + page_size]

    for _, row in page_alerts.iterrows():
        level = row["alert_level"]
        level_color = ALERT_COLORS.get(level, "#ffffff")

        status_icon = {"待处理": "🔴", "已确认": "🟡", "已修复": "🟢"}.get(row["status"], "⚪")

        st.markdown(f"""
        <div class="alert-row level-{level}">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <strong style="color:{level_color};">[{level}]</strong>
                    <span style="margin-left:8px;">{row['defect_type_zh']}</span>
                    <span style="color:{COLORS['text_secondary']}; margin-left:12px;">
                        置信度: <strong>{row['confidence']:.2%}</strong>
                    </span>
                </div>
                <div>
                    {status_icon} {row['status']}
                    <span style="color:{COLORS['text_secondary']}; margin-left:12px; font-size:12px;">
                        {row['timestamp'].strftime('%m-%d %H:%M')}
                    </span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── 批量操作 ──
    st.markdown("<br>", unsafe_allow_html=True)
    render_section_title("批量操作", "")

    col_op1, col_op2 = st.columns(2)
    with col_op1:
        if st.button("✅ 将所有「待处理」标记为「已确认」"):
            st.success("操作成功（模拟）— 所有待处理告警已标记为已确认")
    with col_op2:
        if st.button("🔧 将所有「已确认」标记为「已修复」"):
            st.success("操作成功（模拟）— 所有已确认告警已标记为已修复")
