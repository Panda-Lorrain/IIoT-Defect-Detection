"""
页面3: 数据看板 - 工业表面缺陷智能检测系统
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES
from utils.styles import render_section_title, render_metric_card
from utils.mock_data import generate_mock_data


# ── 公共图表布局模板 ──────────────────────────────────────
_DARK_LAYOUT = dict(
    paper_bgcolor=COLORS["bg_card"],
    plot_bgcolor=COLORS["bg_card"],
    font=dict(color=COLORS["text_primary"], size=13, family="Segoe UI, sans-serif"),
    margin=dict(t=30, b=40, l=55, r=20),
    height=420,
)
_AXIS_STYLE = dict(
    gridcolor="#2a2a4a",
    zerolinecolor="#2a2a4a",
    linecolor="#3a3a5a",
    tickfont=dict(color=COLORS["text_secondary"]),
    title_font=dict(color=COLORS["text_primary"], size=13),
)

# 缺陷类型中文名 → 颜色 映射
_COLOR_MAP_ZH = {v["zh"]: v["color"] for v in DEFECT_CLASSES.values()}


def _apply_dark_theme(fig, height=420, show_legend=True):
    """统一为 Plotly 图表施加深色工业主题。"""
    layout_updates = {**_DARK_LAYOUT, "height": height}
    if not show_legend:
        layout_updates["showlegend"] = False
    fig.update_layout(**layout_updates)
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)
    return fig


# ── 各子模块 ──────────────────────────────────────────────

def _render_filters(df: pd.DataFrame):
    """时间范围 + 缺陷类型筛选器，返回 filtered_df 和 defects_df。"""
    render_section_title("⏱ 时间范围与类型筛选", "选择要分析的日期区间和缺陷类别")

    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date = st.date_input(
            "开始日期",
            value=max_date - timedelta(days=7),
            min_value=min_date,
            max_value=max_date,
            key="analytics_start",
        )
    with col_d2:
        end_date = st.date_input(
            "结束日期",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="analytics_end",
        )

    # 缺陷类型多选
    all_types = ["全部"] + [v["zh"] for v in DEFECT_CLASSES.values()]
    selected_types = st.multiselect(
        "缺陷类型（留空=全部）",
        options=[v["zh"] for v in DEFECT_CLASSES.values()],
        default=[v["zh"] for v in DEFECT_CLASSES.values()],
        key="analytics_types",
    )

    # 日期筛选
    mask = (df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)
    filtered_df = df[mask].copy()

    # 类型筛选
    defects_df = filtered_df[filtered_df["defect_type"] != "normal"].copy()
    if selected_types:
        defects_df = defects_df[defects_df["defect_type_zh"].isin(selected_types)]

    return filtered_df, defects_df, start_date, end_date


def _render_summary_metrics(filtered_df: pd.DataFrame, defects_df: pd.DataFrame):
    """筛选结果统计指标卡片行。"""
    total = len(filtered_df)
    defect_count = len(defects_df)
    alert_count = int(defects_df["is_alert"].sum()) if not defects_df.empty else 0
    avg_conf = defects_df["confidence"].mean() if not defects_df.empty else 0
    defect_rate = (defect_count / total * 100) if total > 0 else 0

    # 待处理
    pending = len(defects_df[defects_df["status"] == "待处理"]) if not defects_df.empty else 0

    cols = st.columns(6)
    metrics = [
        ("检测总数", f"{total:,}", "blue"),
        ("缺陷记录", f"{defect_count:,}", "orange"),
        ("缺陷率", f"{defect_rate:.1f}%", "orange"),
        ("告警数", f"{alert_count:,}", "red"),
        ("平均置信度", f"{avg_conf:.2%}", "green"),
        ("待处理", f"{pending:,}", "red"),
    ]
    for col, (label, value, color) in zip(cols, metrics):
        with col:
            render_metric_card(label, value, color)

    st.markdown(f"""
    <div style="text-align:center; color:{COLORS['text_secondary']}; margin:8px 0 24px 0; font-size:14px;">
        筛选范围内共 <b style="color:{COLORS['industrial_blue']}">{total:,}</b> 条检测记录，
        其中 <b style="color:{COLORS['alert_orange']}">{defect_count:,}</b> 条含缺陷
    </div>
    """, unsafe_allow_html=True)


def _render_bar_chart(defects_df: pd.DataFrame):
    """各类缺陷统计柱状图。"""
    if defects_df.empty:
        st.info("所选时间段内无缺陷记录")
        return

    type_counts = defects_df.groupby("defect_type_zh").size().reset_index(name="count")
    type_counts = type_counts.sort_values("count", ascending=False)

    fig = px.bar(
        type_counts,
        x="defect_type_zh",
        y="count",
        color="defect_type_zh",
        color_discrete_map=_COLOR_MAP_ZH,
        text="count",
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color=COLORS["text_primary"], size=14),
        marker_line_width=0,
        width=0.6,
    )
    fig.update_layout(
        xaxis=dict(title="缺陷类型"),
        yaxis=dict(title="检出数量"),
        showlegend=False,
    )
    fig = _apply_dark_theme(fig, height=440)
    # 柱状图 hover
    fig.update_traces(hovertemplate="<b>%{x}</b><br>数量: %{y:,}<extra></extra>")
    st.plotly_chart(fig, use_container_width=True)


def _render_confidence_hist(defects_df: pd.DataFrame):
    """置信度分布直方图。"""
    if defects_df.empty:
        st.info("所选时间段内无缺陷记录")
        return

    fig = px.histogram(
        defects_df,
        x="confidence",
        nbins=30,
        color_discrete_sequence=[COLORS["industrial_blue"]],
        opacity=0.85,
    )
    fig.add_vline(
        x=0.5,
        line_dash="dash",
        line_color=COLORS["alert_orange"],
        line_width=2,
        annotation_text="告警阈值 0.5",
        annotation_font_color=COLORS["alert_orange"],
        annotation_font_size=12,
    )
    fig.add_vline(
        x=defects_df["confidence"].mean(),
        line_dash="dot",
        line_color=COLORS["success_green"],
        line_width=2,
        annotation_text=f"均值 {defects_df['confidence'].mean():.2f}",
        annotation_font_color=COLORS["success_green"],
        annotation_font_size=12,
    )
    fig.update_layout(
        xaxis=dict(title="置信度"),
        yaxis=dict(title="数量"),
        bargap=0.05,
        showlegend=False,
    )
    fig.update_traces(hovertemplate="置信度: %{x:.2f}<br>数量: %{y:,}<extra></extra>")
    fig = _apply_dark_theme(fig, height=440)
    st.plotly_chart(fig, use_container_width=True)


def _render_daily_trend(defects_df: pd.DataFrame):
    """每日缺陷趋势面积图。"""
    if defects_df.empty:
        st.info("无数据")
        return

    daily = defects_df.groupby(defects_df["timestamp"].dt.date).size().reset_index(name="count")
    daily.columns = ["date", "count"]

    fig = px.area(
        daily,
        x="date",
        y="count",
        color_discrete_sequence=[COLORS["alert_orange"]],
    )
    fig.update_traces(
        fillcolor=f"rgba(255, 107, 53, 0.12)",
        line=dict(width=2.5),
        hovertemplate="<b>%{x}</b><br>缺陷数: %{y:,}<extra></extra>",
    )
    # 均值参考线
    avg = daily["count"].mean()
    fig.add_hline(
        y=avg,
        line_dash="dot",
        line_color=COLORS["industrial_blue"],
        line_width=1.5,
        annotation_text=f"日均 {avg:.1f}",
        annotation_font_color=COLORS["industrial_blue"],
        annotation_font_size=12,
    )
    fig.update_layout(
        xaxis=dict(title="日期"),
        yaxis=dict(title="缺陷数量"),
    )
    fig = _apply_dark_theme(fig, height=320)
    st.plotly_chart(fig, use_container_width=True)


def _render_heatmap(defects_df: pd.DataFrame):
    """缺陷类型 x 日期 热力图。"""
    if defects_df.empty:
        st.info("无数据")
        return

    df_heat = defects_df.copy()
    df_heat["date"] = df_heat["timestamp"].dt.date.astype(str)
    pivot = df_heat.groupby(["date", "defect_type_zh"]).size().reset_index(name="count")
    pivot = pivot.pivot(index="defect_type_zh", columns="date", values="count").fillna(0).astype(int)

    # 保证列有序（按日期）
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale=[
            [0.0, "#1a1a2e"],
            [0.2, "#0d3b66"],
            [0.5, "#0099cc"],
            [0.8, COLORS["industrial_blue"]],
            [1.0, "#00ffff"],
        ],
        showscale=True,
        hovertemplate="<b>%{y}</b> | %{x}<br>数量: %{z}<extra></extra>",
        colorbar=dict(
            title=dict(text="数量", font=dict(color=COLORS["text_secondary"])),
            tickfont=dict(color=COLORS["text_secondary"]),
            outlinewidth=0,
            thickness=15,
        ),
    ))
    fig.update_layout(
        xaxis=dict(title="日期", tickangle=-45),
        yaxis=dict(title="缺陷类型"),
    )
    fig = _apply_dark_theme(fig, height=380)
    st.plotly_chart(fig, use_container_width=True)


def _render_boxplot(defects_df: pd.DataFrame):
    """置信度箱线图（按缺陷类型分组）。"""
    if defects_df.empty:
        st.info("无数据")
        return

    # 排序：按中位数
    order = defects_df.groupby("defect_type_zh")["confidence"].median().sort_values().index.tolist()

    fig = go.Figure()
    for cls_zh in order:
        subset = defects_df[defects_df["defect_type_zh"] == cls_zh]
        color = _COLOR_MAP_ZH.get(cls_zh, COLORS["industrial_blue"])
        fig.add_trace(go.Box(
            y=subset["confidence"],
            name=cls_zh,
            marker_color=color,
            boxmean="sd",
            boxpoints="outliers",
            line=dict(color=color, width=1.5),
            fillcolor=f"{color}44",
            hovertemplate="<b>%{fullData.name}</b><br>置信度: %{y:.4f}<extra></extra>",
        ))

    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color=COLORS["alert_orange"],
        line_width=1.5,
        annotation_text="告警阈值",
        annotation_font_color=COLORS["alert_orange"],
        annotation_font_size=11,
    )
    fig.update_layout(
        yaxis=dict(title="置信度", range=[0, 1.05]),
        xaxis=dict(title="缺陷类型"),
        showlegend=False,
        boxgap=0.25,
        boxgroupgap=0.1,
    )
    fig = _apply_dark_theme(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)


def _render_data_table(filtered_df: pd.DataFrame, start_date, end_date):
    """检测记录明细表格 + CSV 导出。"""
    render_section_title("📋 检测记录明细", "筛选时间段内的完整检测记录（带颜色标记）")

    # 预处理
    display_cols = ["timestamp", "defect_type_zh", "confidence", "is_alert", "alert_level", "status"]
    display_df = filtered_df[display_cols].copy()
    display_df.columns = ["时间", "缺陷类型", "置信度", "是否告警", "告警级别", "处理状态"]
    display_df["时间"] = display_df["时间"].dt.strftime("%Y-%m-%d %H:%M:%S")
    display_df["是否告警"] = display_df["是否告警"].map({True: "⚠️ 是", False: "否"})

    # 条件格式色
    def _highlight_row(row):
        styles = []
        if row["是否告警"] == "⚠️ 是":
            if "紧急" in str(row.get("告警级别", "")):
                bg = "#ff475718"
            elif "严重" in str(row.get("告警级别", "")):
                bg = "#ff6b3518"
            else:
                bg = "#ffa50218"
        elif row["缺陷类型"] != "正常":
            bg = "#00d4ff08"
        else:
            bg = ""
        styles = [f"background-color: {bg}" if bg else "" for _ in row]
        return styles

    # 置信度颜色条
    styled_df = display_df.style.apply(_highlight_row, axis=1)
    styled_df = styled_df.format({"置信度": "{:.2%}"})

    # 显示表格
    st.dataframe(
        styled_df,
        use_container_width=True,
        height=420,
        hide_index=True,
        column_config={
            "置信度": st.column_config.ProgressColumn(
                "置信度",
                help="检测置信度",
                format="%.2f",
                min_value=0,
                max_value=1,
            ),
            "缺陷类型": st.column_config.TextColumn("缺陷类型"),
            "告警级别": st.column_config.TextColumn("告警级别"),
            "处理状态": st.column_config.TextColumn("处理状态"),
        },
    )

    # CSV 导出
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    col_export1, col_export2 = st.columns([3, 1])
    with col_export2:
        csv = display_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 导出筛选结果 CSV",
            data=csv,
            file_name=f"detection_{start_date}_{end_date}.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ── 主入口 ────────────────────────────────────────────────

def show():
    """渲染数据看板页面"""
    # 页面标题
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:14px; margin-bottom:6px;">
        <span style="font-size:36px;">📈</span>
        <div>
            <div style="font-size:28px; font-weight:800; color:{COLORS['industrial_blue']};">数据看板</div>
            <div style="font-size:14px; color:{COLORS['text_secondary']};">工业表面缺陷智能检测 · 深度分析</div>
        </div>
    </div>
    <hr style="border:0; height:1px; background:linear-gradient(90deg, {COLORS['industrial_blue']}44, transparent); margin:12px 0 24px 0;">
    """, unsafe_allow_html=True)

    # 加载模拟数据
    df = generate_mock_data()

    # ── 1. 筛选器 ──
    filtered_df, defects_df, start_date, end_date = _render_filters(df)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── 2. 统计指标 ──
    _render_summary_metrics(filtered_df, defects_df)

    # ── 3. 柱状图 + 置信度直方图 ──
    col_bar, col_hist = st.columns(2)
    with col_bar:
        render_section_title("📊 各类缺陷统计", "各缺陷类型检出数量")
        _render_bar_chart(defects_df)
    with col_hist:
        render_section_title("📉 置信度分布", "所有缺陷检测的置信度直方图")
        _render_confidence_hist(defects_df)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── 4. 每日趋势面积图 ──
    render_section_title("📆 每日缺陷趋势", "时间段内每天的缺陷检出数量变化")
    _render_daily_trend(defects_df)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── 5. 热力图 + 箱线图 ──
    col_heat, col_box = st.columns(2)
    with col_heat:
        render_section_title("🌡️ 缺陷类型热力图", "按天 × 缺陷类型的检出分布")
        _render_heatmap(defects_df)
    with col_box:
        render_section_title("📦 置信度箱线图", "按缺陷类型分组的置信度分布")
        _render_boxplot(defects_df)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── 6. 数据表格 + 导出 ──
    _render_data_table(filtered_df, start_date, end_date)
