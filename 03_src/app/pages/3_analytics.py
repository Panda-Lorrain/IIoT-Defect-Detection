"""
页面3: 数据看板
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES
from utils.styles import render_section_title, render_metric_card
from utils.mock_data import generate_mock_data


def show():
    """渲染数据看板页面"""
    st.title("📈 数据看板")
    st.markdown("---")

    df = generate_mock_data()

    # ── 时间范围筛选 ──
    render_section_title("时间范围筛选", "选择要分析的时间段")

    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input("开始日期", value=max_date - timedelta(days=7), min_value=min_date, max_value=max_date)
    with col_d2:
        end_date = st.date_input("结束日期", value=max_date, min_value=min_date, max_value=max_date)

    # 筛选数据
    mask = (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
    filtered_df = df[mask].copy()

    # 仅缺陷记录
    defects_df = filtered_df[filtered_df["defect_type"] != "normal"]

    st.markdown(f"筛选范围内共 **{len(filtered_df)}** 条检测记录，其中 **{len(defects_df)}** 条含缺陷。")
    st.markdown("<br>", unsafe_allow_html=True)

    # ── 各类缺陷统计柱状图 ──
    col_bar, col_hist = st.columns(2)

    with col_bar:
        render_section_title("各类缺陷统计", "各缺陷类型检出数量")

        if not defects_df.empty:
            type_counts = defects_df.groupby("defect_type_zh").size().reset_index(name="count")
            type_counts = type_counts.sort_values("count", ascending=False)

            # 按缺陷类型映射颜色
            color_map = {v["zh"]: v["color"] for v in DEFECT_CLASSES.values()}

            fig_bar = px.bar(
                type_counts,
                x="defect_type_zh",
                y="count",
                color="defect_type_zh",
                color_discrete_map=color_map,
                text="count",
            )
            fig_bar.update_traces(textposition="outside", textfont_color=COLORS["text_primary"])
            fig_bar.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                xaxis=dict(title="缺陷类型", gridcolor="#2a2a4a"),
                yaxis=dict(title="检出数量", gridcolor="#2a2a4a"),
                showlegend=False,
                height=400,
                margin=dict(t=20, b=40, l=50, r=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("所选时间段内无缺陷记录")

    # ── 置信度分布直方图 ──
    with col_hist:
        render_section_title("置信度分布", "所有缺陷检测的置信度分布")

        if not defects_df.empty:
            fig_hist = px.histogram(
                defects_df,
                x="confidence",
                nbins=30,
                color_discrete_sequence=[COLORS["industrial_blue"]],
                opacity=0.85,
            )
            fig_hist.add_vline(
                x=0.5, line_dash="dash", line_color=COLORS["alert_orange"],
                annotation_text="告警阈值 0.5",
            )
            fig_hist.update_layout(
                paper_bgcolor=COLORS["bg_card"],
                plot_bgcolor=COLORS["bg_card"],
                font=dict(color=COLORS["text_primary"], size=13),
                xaxis=dict(title="置信度", gridcolor="#2a2a4a"),
                yaxis=dict(title="数量", gridcolor="#2a2a4a"),
                showlegend=False,
                height=400,
                margin=dict(t=20, b=40, l=50, r=20),
                bargap=0.05,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("所选时间段内无缺陷记录")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 每日缺陷趋势 ──
    render_section_title("每日缺陷趋势", "时间段内每天的缺陷检出数量")

    if not defects_df.empty:
        daily_defects = defects_df.groupby(defects_df["timestamp"].dt.date).size().reset_index(name="count")
        daily_defects.columns = ["date", "count"]

        fig_daily = px.area(
            daily_defects,
            x="date",
            y="count",
            color_discrete_sequence=[COLORS["alert_orange"]],
        )
        fig_daily.update_traces(fillcolor=f"rgba(255, 107, 53, 0.15)")
        fig_daily.update_layout(
            paper_bgcolor=COLORS["bg_card"],
            plot_bgcolor=COLORS["bg_card"],
            font=dict(color=COLORS["text_primary"], size=13),
            xaxis=dict(title="日期", gridcolor="#2a2a4a"),
            yaxis=dict(title="缺陷数量", gridcolor="#2a2a4a"),
            height=300,
            margin=dict(t=10, b=40, l=50, r=20),
        )
        st.plotly_chart(fig_daily, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 数据表格 ──
    render_section_title("检测记录明细", "筛选时间段内的完整检测记录")

    display_cols = ["timestamp", "defect_type_zh", "confidence", "is_alert", "alert_level", "status"]
    display_df = filtered_df[display_cols].copy()
    display_df.columns = ["时间", "缺陷类型", "置信度", "是否告警", "告警级别", "处理状态"]
    display_df["时间"] = display_df["时间"].dt.strftime("%Y-%m-%d %H:%M:%S")
    display_df["是否告警"] = display_df["是否告警"].map({True: "⚠️ 是", False: "否"})

    st.dataframe(display_df, use_container_width=True, height=400)

    # 导出按钮
    csv = display_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "📥 导出 CSV",
        data=csv,
        file_name=f"detection_data_{start_date}_{end_date}.csv",
        mime="text/csv",
    )
