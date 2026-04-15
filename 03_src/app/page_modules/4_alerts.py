"""
页面4: 告警中心 — 工业表面缺陷智能检测系统
完整交互：筛选、图表、分页列表、批量操作（直接修改 session_state 中的 mock data）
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

PAGE_SIZE = 10


def _get_alert_df() -> pd.DataFrame:
    """获取或初始化告警数据（存在 session_state 中以支持批量修改）"""
    if "alerts_df" not in st.session_state:
        raw = generate_mock_data()
        st.session_state.alerts_df = raw[raw["is_alert"] == True].copy()
    return st.session_state.alerts_df


def _reset_alert_df():
    """重新生成告警数据"""
    raw = generate_mock_data()
    st.session_state.alerts_df = raw[raw["is_alert"] == True].copy()


def _render_alert_card(row, colors_config):
    """渲染单条告警的 HTML 卡片"""
    level = row["alert_level"]
    level_color = ALERT_COLORS.get(level, "#ffffff")
    status_icon = {"待处理": "🔴", "已确认": "🟡", "已修复": "🟢"}.get(row["status"], "⚪")
    status_color = {"待处理": "#ff4757", "已确认": "#ffa502", "已修复": "#00ff88"}.get(row["status"], "#aaa")
    ts_str = row["timestamp"].strftime("%m-%d %H:%M") if pd.notna(row["timestamp"]) else ""
    conf = row.get("confidence", 0)
    conf_str = f"{conf:.2%}" if pd.notna(conf) else "N/A"
    defect_zh = row.get("defect_type_zh", "未知")

    # 找到缺陷颜色
    defect_color = "#ffffff"
    for cls_info in DEFECT_CLASSES.values():
        if cls_info["zh"] == defect_zh:
            defect_color = cls_info["color"]
            break

    html = f"""
    <div style="
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        border-left: 5px solid {level_color};
        background: linear-gradient(135deg, {level_color}10, {level_color}05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-family: 'Segoe UI', sans-serif;
    ">
        <div style="display:flex; align-items:center; gap:14px;">
            <div style="
                background: {level_color}22;
                color: {level_color};
                padding: 4px 12px;
                border-radius: 6px;
                font-weight: 700;
                font-size: 13px;
                letter-spacing: 1px;
            ">{level}</div>
            <div>
                <span style="color:{defect_color}; font-weight:600; font-size:15px;">{defect_zh}</span>
                <span style="color:{colors_config['text_secondary']}; margin-left:14px; font-size:13px;">
                    置信度: <b style="color:{colors_config['text_primary']}">{conf_str}</b>
                </span>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:12px;">
            <span style="color:{status_color}; font-weight:600; font-size:14px;">
                {status_icon} {row['status']}
            </span>
            <span style="color:{colors_config['text_secondary']}; font-size:12px;">
                {ts_str}
            </span>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _build_donut_chart(alert_df):
    """告警级别环形图"""
    level_counts = alert_df["alert_level"].value_counts().reset_index()
    level_counts.columns = ["level", "count"]

    fig = px.pie(
        level_counts,
        values="count",
        names="level",
        hole=0.55,
        color="level",
        color_discrete_map=ALERT_COLORS,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label+value",
        marker=dict(line=dict(color="#0e1117", width=2)),
        textfont=dict(color="#e0e0e0", size=13),
    )
    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text_primary"], size=13),
        margin=dict(t=30, b=20, l=20, r=20),
        height=340,
        showlegend=False,
    )
    return fig


def _build_status_bar(alert_df):
    """处理状态柱状图"""
    status_counts = alert_df["status"].value_counts().reset_index()
    status_counts.columns = ["status", "count"]
    status_colors = {"待处理": "#ff4757", "已确认": "#ffa502", "已修复": "#00ff88"}

    fig = px.bar(
        status_counts,
        x="status",
        y="count",
        color="status",
        color_discrete_map=status_colors,
        text="count",
    )
    fig.update_traces(
        textposition="outside",
        textfont_color=COLORS["text_primary"],
        textfont_size=14,
        marker=dict(cornerRadius=6),
    )
    fig.update_layout(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text_primary"], size=13),
        xaxis=dict(title="处理状态", gridcolor="#2a2a4a", linecolor="#2a2a4a"),
        yaxis=dict(title="数量", gridcolor="#2a2a4a", linecolor="#2a2a4a"),
        showlegend=False,
        height=340,
        margin=dict(t=30, b=50, l=50, r=20),
        bargap=0.4,
    )
    return fig


def show():
    """渲染告警中心页面"""
    st.title("🚨 告警中心")
    st.markdown("---")

    # ── 获取告警数据 ──
    alert_df_all = _get_alert_df()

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

        **处理状态流转：**
        - 待处理 → 已确认 → 已修复
        """)

    # ── 三个 multiselect 筛选器 ──
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        level_filter = st.multiselect(
            "🔔 告警级别",
            options=["紧急", "严重", "一般"],
            default=["紧急", "严重", "一般"],
            key="alert_level_filter",
        )
    with col_f2:
        status_filter = st.multiselect(
            "📊 处理状态",
            options=["待处理", "已确认", "已修复"],
            default=["待处理", "已确认", "已修复"],
            key="alert_status_filter",
        )
    with col_f3:
        defect_opts = [v["zh"] for v in DEFECT_CLASSES.values()]
        defect_filter = st.multiselect(
            "🔍 缺陷类型",
            options=defect_opts,
            default=defect_opts,
            key="alert_defect_filter",
        )

    # ── 应用筛选 ──
    alert_df = alert_df_all.copy()
    if level_filter:
        alert_df = alert_df[alert_df["alert_level"].isin(level_filter)]
    if status_filter:
        alert_df = alert_df[alert_df["status"].isin(status_filter)]
    if defect_filter:
        alert_df = alert_df[alert_df["defect_type_zh"].isin(defect_filter)]
    alert_df = alert_df.sort_values("timestamp", ascending=False).reset_index(drop=True)

    # ── 4 个统计卡片 ──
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

    # ── 两列图表 ──
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        render_section_title("告警级别分布", "")
        if total_alerts > 0:
            st.plotly_chart(_build_donut_chart(alert_df), use_container_width=True)
        else:
            st.info("当前筛选条件下无告警数据")

    with col_chart2:
        render_section_title("处理状态统计", "")
        if total_alerts > 0:
            st.plotly_chart(_build_status_bar(alert_df), use_container_width=True)
        else:
            st.info("当前筛选条件下无告警数据")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 告警列表（分页 + 卡片样式） ──
    render_section_title("告警记录", f"共 {total_alerts} 条告警")

    if total_alerts == 0:
        st.info("当前筛选条件下没有匹配的告警记录。")
    else:
        total_pages = max(1, (total_alerts + PAGE_SIZE - 1) // PAGE_SIZE)

        # 分页控制
        col_page1, col_page2, col_page3 = st.columns([1, 3, 1])
        with col_page1:
            current_page = st.number_input(
                "页码", min_value=1, max_value=total_pages, value=1, key="alert_page"
            )
        with col_page2:
            # 页码指示器
            st.markdown(
                f'<div style="text-align:center; padding-top:30px; color:{COLORS["text_secondary"]};">'
                f'第 <b style="color:{COLORS["industrial_blue"]}">{current_page}</b> / {total_pages} 页'
                f'</div>',
                unsafe_allow_html=True,
            )
        with col_page3:
            st.markdown(
                f'<div style="text-align:right; padding-top:30px; color:{COLORS["text_secondary"]}; font-size:13px;">'
                f'每页 {PAGE_SIZE} 条</div>',
                unsafe_allow_html=True,
            )

        start_idx = (current_page - 1) * PAGE_SIZE
        page_alerts = alert_df.iloc[start_idx:start_idx + PAGE_SIZE]

        for _, row in page_alerts.iterrows():
            _render_alert_card(row, COLORS)

    # ── 批量操作 ──
    st.markdown("<br>", unsafe_allow_html=True)
    render_section_title("批量操作", "直接修改数据状态（模拟）")

    # 显示可操作数量提示
    df = _get_alert_df()
    n_pending = len(df[df["status"] == "待处理"])
    n_confirmed = len(df[df["status"] == "已确认"])

    col_op1, col_op2, col_op3 = st.columns([2, 2, 1])
    with col_op1:
        if st.button(
            f"✅ 将所有「待处理」标记为「已确认」  ({n_pending} 条)",
            use_container_width=True,
            key="btn_confirm_all",
        ):
            if n_pending > 0:
                st.session_state.alerts_df.loc[
                    st.session_state.alerts_df["status"] == "待处理", "status"
                ] = "已确认"
                st.success(f"✅ 已将 {n_pending} 条待处理告警标记为「已确认」")
                st.rerun()
            else:
                st.warning("当前没有待处理的告警")

    with col_op2:
        if st.button(
            f"🔧 将所有「已确认」标记为「已修复」  ({n_confirmed} 条)",
            use_container_width=True,
            key="btn_fix_all",
        ):
            if n_confirmed > 0:
                st.session_state.alerts_df.loc[
                    st.session_state.alerts_df["status"] == "已确认", "status"
                ] = "已修复"
                st.success(f"🔧 已将 {n_confirmed} 条已确认告警标记为「已修复」")
                st.rerun()
            else:
                st.warning("当前没有已确认待修复的告警")

    with col_op3:
        if st.button(
            "🔄 重置数据",
            use_container_width=True,
            key="btn_reset_alerts",
        ):
            _reset_alert_df()
            st.success("数据已重置为初始状态")
            st.rerun()
