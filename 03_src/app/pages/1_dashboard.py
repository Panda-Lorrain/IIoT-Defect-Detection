"""
页面1: 首页仪表盘
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES
from utils.styles import render_metric_card, render_section_title
from utils.mock_data import generate_mock_data, get_daily_summary, get_defect_distribution


def show():
    """渲染首页仪表盘"""
    st.title("📊 首页仪表盘")
    st.markdown("---")

    # ── 加载数据 ──
    df = generate_mock_data()
    daily = get_daily_summary(df)
    dist = get_defect_distribution(df)

    today = datetime.now().date()
    today_df = df[df["timestamp"].dt.date == today]

    # ── 统计卡片 ──
    today_total = len(today_df)
    if today_total == 0:
        # 如果今天数据太少, 用最近一天
        last_date = df["timestamp"].dt.date.max()
        today_df = df[df["timestamp"].dt.date == last_date]
        today_total = len(today_df)

    today_defects = today_df[today_df["defect_type"] != "normal"]
    defect_rate = (len(today_defects) / today_total * 100) if today_total > 0 else 0
    today_alerts = today_df[today_df["is_alert"] == True]
    alert_count = len(today_alerts)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("今日检测数", f"{today_total:,}", "blue")
    with col2:
        render_metric_card("缺陷率", f"{defect_rate:.1f}%", "orange")
    with col3:
        render_metric_card("告警数", f"{alert_count}", "red")
    with col4:
        render_metric_card("系统状态", "● 运行中", "green")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 缺陷分布饼图 ──
    col_left, col_right = st.columns(2)

    with col_left:
        render_section_title("缺陷类型分布", "所有检测记录中各缺陷类型占比")
        if not dist.empty:
            fig_pie = px.pie(
                dist,
                values="count",
                names="defect_type_zh",
                hole=0.45,
                color="defect_type_zh",
                color_discrete_sequence=[DEFECT_CLASSES[i]["color"] for i in range(6)
                                         if DEFECT_CLASSES[i]["en"] in dist["defect_type"].values],
            )
            fig_pie.update_traces(
                textposition="inside",
                textinfo="percent+label",
                marker=dict(line=dict(color="#0e1117", width=2)),
            )
            fig_pie.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                margin=dict(t=20, b=20, l=20, r=20),
                showlegend=False,
                height=360,
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("暂无缺陷分布数据")

    # ── 近7天趋势折线图 ──
    with col_right:
        render_section_title("近 7 天检测趋势", "检测数量与缺陷率变化")
        last7 = daily.tail(7).copy()
        fig_trend = go.Figure()

        fig_trend.add_trace(go.Scatter(
            x=last7["date"],
            y=last7["total"],
            name="检测数",
            mode="lines+markers",
            line=dict(color=COLORS["industrial_blue"], width=2.5),
            marker=dict(size=8),
            fill="tozeroy",
            fillcolor=f"rgba(0, 212, 255, 0.08)",
        ))
        fig_trend.add_trace(go.Scatter(
            x=last7["date"],
            y=last7["defect_rate"],
            name="缺陷率 (%)",
            mode="lines+markers",
            line=dict(color=COLORS["alert_orange"], width=2.5, dash="dot"),
            marker=dict(size=8),
            yaxis="y2",
        ))

        fig_trend.update_layout(
            paper_bgcolor=COLORS["bg_card"],
            plot_bgcolor=COLORS["bg_card"],
            font=dict(color=COLORS["text_primary"], size=12),
            margin=dict(t=20, b=20, l=50, r=50),
            height=360,
            xaxis=dict(gridcolor="#2a2a4a"),
            yaxis=dict(title="检测数", gridcolor="#2a2a4a"),
            yaxis2=dict(title="缺陷率 (%)", overlaying="y", side="right", gridcolor="#2a2a4a"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 最近告警列表 ──
    render_section_title("最近告警", "最近 20 条告警记录")
    alert_df = df[df["is_alert"] == True].sort_values("timestamp", ascending=False).head(20)
    if not alert_df.empty:
        display_df = alert_df[["timestamp", "defect_type_zh", "confidence", "alert_level", "status"]].copy()
        display_df.columns = ["时间", "缺陷类型", "置信度", "告警级别", "状态"]
        display_df["时间"] = display_df["时间"].dt.strftime("%Y-%m-%d %H:%M")

        # 用颜色标记告警级别
        def _color_level(val):
            colors = {"紧急": "#ff4757", "严重": "#ff6b35", "一般": "#ffa502"}
            c = colors.get(val, "")
            return f"color: {c}; font-weight: bold;" if c else ""

        def _color_status(val):
            colors = {"待处理": "#ff4757", "已确认": "#ffa502", "已修复": "#00ff88"}
            c = colors.get(val, "")
            return f"color: {c};" if c else ""

        styled = display_df.style.applymap(_color_level, subset=["告警级别"])
        styled = styled.applymap(_color_status, subset=["状态"])
        st.dataframe(styled, use_container_width=True, height=350)
    else:
        st.success("当前无告警记录 ✅")
