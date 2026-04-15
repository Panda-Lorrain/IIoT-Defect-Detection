"""
页面1: 首页仪表盘 — 工业表面缺陷智能检测系统
视觉震撼版 / 竞赛展示用
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import time
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, DEFECT_CLASSES, ALERT_COLORS
from utils.styles import render_metric_card, render_section_title
from utils.mock_data import generate_mock_data, get_daily_summary, get_defect_distribution


# ── 局部颜色常量 ──────────────────────────────────────────
_BG       = COLORS["bg_dark"]
_CARD     = COLORS["bg_card"]
_BLUE     = COLORS["industrial_blue"]
_ORANGE   = COLORS["alert_orange"]
_GREEN    = COLORS["success_green"]
_RED      = COLORS["danger_red"]
_TEXT     = COLORS["text_primary"]
_TEXT2    = COLORS["text_secondary"]
_GRID     = "#2a2a4a"


# ══════════════════════════════════════════════════════════
#  顶栏：标题 + 实时时钟 + 系统状态指示灯
# ══════════════════════════════════════════════════════════
def _render_header():
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(f"""
    <div style="
        display:flex; justify-content:space-between; align-items:center;
        padding: 8px 0 4px 0;
    ">
        <div>
            <span style="font-size:28px; font-weight:800; color:{_BLUE};
                         letter-spacing:1px;">
                🏭 工业缺陷智能检测系统
            </span>
            <span style="font-size:14px; color:{_TEXT2}; margin-left:16px;">
                — 首页仪表盘
            </span>
        </div>
        <div style="display:flex; align-items:center; gap:18px;">
            <span style="font-size:13px; color:{_TEXT2}; font-family:monospace;">
                {now_str}
            </span>
            <span style="display:inline-flex; align-items:center; gap:6px;
                         font-size:13px; color:{_GREEN};">
                <span style="
                    width:10px; height:10px; border-radius:50%;
                    background:{_GREEN};
                    box-shadow: 0 0 8px {_GREEN}, 0 0 20px {_GREEN}55;
                    animation: blink 1.2s ease-in-out infinite alternate;
                "></span>
                在线运行
            </span>
        </div>
    </div>
    <style>
        @keyframes blink {{
            0%   {{ opacity: 1; }}
            100% {{ opacity: 0.3; }}
        }}
    </style>
    <hr style="border:none; height:1px;
               background: linear-gradient(90deg, {_BLUE}44, {_BLUE}00);
               margin:4px 0 12px 0;">
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  KPI 指标卡片（带图标 + 趋势 + 动画渐变边框）
# ══════════════════════════════════════════════════════════
def _render_kpi_card(icon: str, label: str, value: str,
                     color: str, delta: str = "", glow: bool = False):
    glow_css = ""
    if glow:
        glow_css = f"""
        box-shadow: 0 0 18px {color}33, inset 0 0 30px {color}08;
        border-image: linear-gradient(135deg, {color}88, transparent, {color}88) 1;
        """

    delta_html = ""
    if delta:
        delta_html = f'<div class="delta">{delta}</div>'

    st.markdown(f"""
    <div class="metric-card" style="
        background: linear-gradient(135deg, {_CARD}, {_CARD}dd);
        border-radius: 14px;
        padding: 20px 22px 16px;
        border: 1px solid {_GRID};
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        {glow_css}
    ">
        <!-- 顶部渐变装饰线 -->
        <div style="
            position:absolute; top:0; left:0; right:0; height:3px;
            background: linear-gradient(90deg, transparent, {color}, transparent);
            opacity: 0.8;
        "></div>
        <!-- 图标 -->
        <div style="font-size:28px; margin-bottom:6px;">{icon}</div>
        <!-- 标签 -->
        <div style="font-size:12px; color:{_TEXT2}; text-transform:uppercase;
                    letter-spacing:1.5px; margin-bottom:6px;">
            {label}
        </div>
        <!-- 数值 -->
        <div style="font-size:34px; font-weight:800; color:{color};
                    font-family:'JetBrains Mono',monospace,sans-serif;
                    text-shadow: 0 0 20px {color}44;">
            {value}
        </div>
        <!-- 趋势 -->
        {delta_html}
    </div>
    <style>
        .metric-card:hover {{
            transform: translateY(-4px) !important;
            box-shadow: 0 12px 35px {color}22 !important;
        }}
        .delta {{
            font-size: 12px;
            color: {_TEXT2};
            margin-top: 6px;
        }}
    </style>
    """, unsafe_allow_html=True)


def _render_kpi_row(today_total, defect_rate, alert_count):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card(
            icon="🔍", label="今日检测数", value=f"{today_total:,}",
            color=_BLUE, delta="▲ 较昨日 +12%",
        )
    with c2:
        _render_kpi_card(
            icon="⚠️", label="缺陷率", value=f"{defect_rate:.1f}%",
            color=_ORANGE,
            delta="▼ 较昨日 -1.2%" if defect_rate < 10 else "▲ 较昨日 +0.8%",
        )
    with c3:
        _render_kpi_card(
            icon="🚨", label="告警数", value=str(alert_count),
            color=_RED, glow=(alert_count > 5),
            delta=f"其中紧急 {max(alert_count // 3, 1)} 条",
        )
    with c4:
        _render_kpi_card(
            icon="⚙️", label="系统状态", value="运行中",
            color=_GREEN, delta="运行时间 72h 15m",
        )


# ══════════════════════════════════════════════════════════
#  缺陷分布环形图（Donut Chart）— 居中标签 + 外发光
# ══════════════════════════════════════════════════════════
def _render_donut(dist: pd.DataFrame):
    if dist.empty:
        st.info("暂无缺陷分布数据")
        return

    # 构建颜色映射
    color_map = {}
    for _, row in dist.iterrows():
        for cls_id, cls_info in DEFECT_CLASSES.items():
            if cls_info["en"] == row["defect_type"]:
                color_map[row["defect_type_zh"]] = cls_info["color"]
                break

    colors = [color_map.get(n, _BLUE) for n in dist["defect_type_zh"]]

    fig = go.Figure(data=[go.Pie(
        values=dist["count"],
        labels=dist["defect_type_zh"],
        hole=0.55,
        marker=dict(
            colors=colors,
            line=dict(color=_BG, width=3),
        ),
        textinfo="percent+label",
        textposition="outside",
        textfont=dict(size=13, color=_TEXT),
        hovertemplate="<b>%{label}</b><br>数量: %{value}<br>占比: %{percent}<extra></extra>",
        pull=[0.03] * len(dist),
        rotation=90,
    )])

    # 中心文字
    total_defects = dist["count"].sum()
    fig.add_annotation(
        text=f"<b>{total_defects}</b><br><span style='font-size:12px;color:{_TEXT2}'>缺陷总数</span>",
        x=0.5, y=0.5,
        font_size=22, font_color=_TEXT,
        showarrow=False,
    )

    fig.update_layout(
        paper_bgcolor=_CARD,
        plot_bgcolor=_CARD,
        font=dict(color=_TEXT, size=12),
        margin=dict(t=30, b=30, l=20, r=20),
        showlegend=False,
        height=400,
        hoverlabel=dict(
            bgcolor=_CARD,
            font_color=_TEXT,
            font_size=14,
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════
#  近7天趋势双轴图（面积 + 折线）
# ══════════════════════════════════════════════════════════
def _render_trend(daily: pd.DataFrame):
    last7 = daily.tail(7).copy()
    if last7.empty:
        st.info("暂无趋势数据")
        return

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # 检测数 — 面积
    fig.add_trace(go.Scatter(
        x=last7["date"],
        y=last7["total"],
        name="检测数量",
        mode="lines+markers+text",
        line=dict(color=_BLUE, width=3, shape="spline"),
        marker=dict(size=9, color=_BLUE, line=dict(color=_BG, width=2)),
        fill="tozeroy",
        fillcolor=f"rgba(0, 212, 255, 0.06)",
        text=last7["total"],
        textposition="top center",
        textfont=dict(size=11, color=_BLUE),
        hovertemplate="<b>%{x}</b><br>检测数: %{y}<extra></extra>",
    ), secondary_y=False)

    # 缺陷率 — 折线
    fig.add_trace(go.Scatter(
        x=last7["date"],
        y=last7["defect_rate"],
        name="缺陷率 (%)",
        mode="lines+markers+text",
        line=dict(color=_ORANGE, width=2.5, dash="dash", shape="spline"),
        marker=dict(size=8, color=_ORANGE, line=dict(color=_BG, width=2),
                    symbol="diamond"),
        text=[f"{v:.1f}%" for v in last7["defect_rate"]],
        textposition="bottom center",
        textfont=dict(size=11, color=_ORANGE),
        hovertemplate="<b>%{x}</b><br>缺陷率: %{y:.1f}%<extra></extra>",
    ), secondary_y=True)

    fig.update_layout(
        paper_bgcolor=_CARD,
        plot_bgcolor=_CARD,
        font=dict(color=_TEXT, size=12),
        margin=dict(t=30, b=30, l=55, r=55),
        height=400,
        hoverlabel=dict(bgcolor=_CARD, font_color=_TEXT),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.08,
            xanchor="center", x=0.5,
            font=dict(size=12, color=_TEXT2),
            bgcolor="rgba(0,0,0,0)",
        ),
    )

    fig.update_xaxes(
        gridcolor=_GRID, gridwidth=0.5,
        tickfont=dict(color=_TEXT2),
        showline=True, linewidth=1, linecolor=_GRID,
    )
    fig.update_yaxes(
        title=dict(text="检测数量", font=dict(color=_BLUE, size=12)),
        gridcolor=_GRID, gridwidth=0.5,
        tickfont=dict(color=_BLUE),
        secondary_y=False,
    )
    fig.update_yaxes(
        title=dict(text="缺陷率 (%)", font=dict(color=_ORANGE, size=12)),
        gridcolor=_GRID, gridwidth=0.5,
        tickfont=dict(color=_ORANGE),
        secondary_y=True,
        showgrid=False,
    )

    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════
#  最近告警列表 — HTML 卡片式渲染
# ══════════════════════════════════════════════════════════
def _render_alert_table(alert_df: pd.DataFrame):
    if alert_df.empty:
        st.markdown(f"""
        <div style="text-align:center; padding:40px; color:{_GREEN};">
            <div style="font-size:48px;">✅</div>
            <div style="font-size:18px; font-weight:600;">当前无告警</div>
            <div style="font-size:13px; color:{_TEXT2}; margin-top:4px;">系统运行正常</div>
        </div>
        """, unsafe_allow_html=True)
        return

    # 表头
    header_html = f"""
    <div style="
        display:grid; grid-template-columns: 1.5fr 1fr 0.8fr 0.8fr 0.8fr;
        padding: 10px 16px; margin-bottom:4px;
        font-size:12px; font-weight:700; color:{_TEXT2};
        text-transform:uppercase; letter-spacing:1px;
        border-bottom: 1px solid {_GRID};
    ">
        <span>⏰ 时间</span>
        <span>🔧 缺陷类型</span>
        <span>📊 置信度</span>
        <span>⚡ 告警级别</span>
        <span>📋 状态</span>
    </div>
    """
    rows_html = ""

    level_colors = {"紧急": _RED, "严重": _ORANGE, "一般": "#ffa502"}
    status_colors = {"待处理": _RED, "已确认": "#ffa502", "已修复": _GREEN}
    status_icons = {"待处理": "⏳", "已确认": "👁️", "已修复": "✅"}

    for _, row in alert_df.head(15).iterrows():
        ts = row["timestamp"].strftime("%m-%d %H:%M") if isinstance(row["timestamp"], pd.Timestamp) else str(row["timestamp"])
        defect_zh = row.get("defect_type_zh", "")
        conf = row.get("confidence", 0)
        level = row.get("alert_level", "")
        status = row.get("status", "")

        # 缺陷类型颜色
        defect_color = _TEXT
        for cls_info in DEFECT_CLASSES.values():
            if cls_info["zh"] == defect_zh:
                defect_color = cls_info["color"]
                break

        lv_color = level_colors.get(level, _TEXT2)
        st_color = status_colors.get(status, _TEXT2)
        st_icon = status_icons.get(status, "")

        # 告警级别是否紧急则加闪烁
        pulse = "animation: pulse-alert 1.5s infinite;" if level == "紧急" else ""

        # 置信度进度条颜色
        conf_pct = conf * 100
        conf_bar_color = _GREEN if conf > 0.7 else (_ORANGE if conf > 0.4 else _RED)

        rows_html += f"""
        <div style="
            display:grid; grid-template-columns: 1.5fr 1fr 0.8fr 0.8fr 0.8fr;
            padding: 10px 16px; margin-bottom:3px;
            border-radius: 8px;
            background: linear-gradient(135deg, {_CARD}, {_CARD}cc);
            border-left: 4px solid {lv_color};
            align-items: center;
            font-size:13px; color:{_TEXT};
            {pulse}
        ">
            <span style="font-family:monospace; color:{_TEXT2};">{ts}</span>
            <span style="color:{defect_color}; font-weight:600;">
                {defect_zh}
            </span>
            <span style="display:flex; align-items:center; gap:4px;">
                <span style="
                    display:inline-block; width:40px; height:4px;
                    border-radius:2px; background:{_GRID};
                    position:relative; overflow:hidden;
                ">
                    <span style="
                        display:block; width:{conf_pct}%; height:100%;
                        background:{conf_bar_color}; border-radius:2px;
                    "></span>
                </span>
                <span style="font-size:12px; font-family:monospace;">{conf:.0%}</span>
            </span>
            <span style="color:{lv_color}; font-weight:700; font-size:12px;">
                {level}
            </span>
            <span style="color:{st_color}; font-size:12px;">
                {st_icon} {status}
            </span>
        </div>
        """

    # 闪烁动画
    full_html = f"""
    <style>
        @keyframes pulse-alert {{
            0%   {{ box-shadow: 0 0 0 0 rgba(255, 71, 87, 0.4); }}
            70%  {{ box-shadow: 0 0 0 10px rgba(255, 71, 87, 0); }}
            100% {{ box-shadow: 0 0 0 0 rgba(255, 71, 87, 0); }}
        }}
    </style>
    <div style="
        max-height: 480px; overflow-y:auto;
        border: 1px solid {_GRID}; border-radius: 12px;
        padding: 8px 0;
        background: {_CARD};
    ">
        {header_html}
        {rows_html}
    </div>
    """
    st.markdown(full_html, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  小型横向柱状图 — 各缺陷类型数量
# ══════════════════════════════════════════════════════════
def _render_defect_bar(dist: pd.DataFrame):
    if dist.empty:
        return

    colors = []
    for _, row in dist.iterrows():
        c = _TEXT2
        for cls_info in DEFECT_CLASSES.values():
            if cls_info["en"] == row["defect_type"]:
                c = cls_info["color"]
                break
        colors.append(c)

    fig = go.Figure(go.Bar(
        x=dist["count"],
        y=dist["defect_type_zh"],
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color=_BG, width=1),
            cornerradius=4,
        ),
        text=dist["count"],
        textposition="outside",
        textfont=dict(color=_TEXT, size=12),
        hovertemplate="<b>%{y}</b><br>数量: %{x}<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor=_CARD,
        plot_bgcolor=_CARD,
        font=dict(color=_TEXT, size=12),
        margin=dict(t=10, b=10, l=10, r=40),
        height=220,
        xaxis=dict(
            showgrid=False, showticklabels=False,
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor=_GRID,
            tickfont=dict(size=13, color=_TEXT),
        ),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════
#  主函数
# ══════════════════════════════════════════════════════════
def show():
    """渲染首页仪表盘"""

    # ── 0. 数据加载 ────────────────────────────────────────
    df = generate_mock_data()
    daily = get_daily_summary(df)
    dist = get_defect_distribution(df)

    today = datetime.now().date()
    today_df = df[df["timestamp"].dt.date == today]

    today_total = len(today_df)
    if today_total == 0:
        last_date = df["timestamp"].dt.date.max()
        today_df = df[df["timestamp"].dt.date == last_date]
        today_total = len(today_df)

    today_defects = today_df[today_df["defect_type"] != "normal"]
    defect_rate = (len(today_defects) / today_total * 100) if today_total > 0 else 0
    today_alerts = today_df[today_df["is_alert"] == True]
    alert_count = len(today_alerts)

    # ── 1. 顶部标题栏 ─────────────────────────────────────
    _render_header()

    # ── 2. KPI 指标卡片 ────────────────────────────────────
    _render_kpi_row(today_total, defect_rate, alert_count)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── 3. 图表区域：左右两列 ─────────────────────────────
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        render_section_title("缺陷类型分布", "各缺陷类型占比统计")
        _render_donut(dist)

        render_section_title("缺陷数量排行", "按类型统计检测数量")
        _render_defect_bar(dist)

    with col_right:
        render_section_title("近 7 天检测趋势", "检测数量与缺陷率变化趋势")
        _render_trend(daily)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── 4. 底部告警列表 ────────────────────────────────────
    render_section_title("🚨 最近告警记录", "最近 15 条告警详情 — 紧急告警闪烁提示")
    alert_df = df[df["is_alert"] == True].sort_values("timestamp", ascending=False).head(15)
    _render_alert_table(alert_df)

    # ── 5. 页脚 ────────────────────────────────────────────
    st.markdown(f"""
    <div style="
        text-align:center; padding:20px 0 8px 0;
        font-size:12px; color:{_TEXT2};
    ">
        ── Industrial Defect Detection System v1.0 · Powered by YOLOv8 ──
    </div>
    """, unsafe_allow_html=True)
