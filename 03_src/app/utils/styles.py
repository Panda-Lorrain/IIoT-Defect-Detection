"""
工业 UI 风格 CSS 注入
"""
import streamlit as st

from .config import COLORS


def inject_styles():
    """向 Streamlit 注入自定义工业深色主题 CSS"""

    css = f"""
    <style>
    /* ── 全局 ─────────────────────────────── */
    .stApp {{
        background-color: {COLORS['bg_dark']};
        color: {COLORS['text_primary']};
    }}

    /* ── 侧边栏 ──────────────────────────── */
    section[data-testid="stSidebar"] {{
        background-color: {COLORS['bg_card']} !important;
        border-right: 1px solid #2a2a4a;
    }}
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {{
        color: {COLORS['text_primary']} !important;
    }}

    /* ── 卡片 ─────────────────────────────── */
    .metric-card {{
        background: {COLORS['bg_card']};
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #2a2a4a;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 212, 255, 0.15);
        border-color: {COLORS['industrial_blue']}33;
    }}
    .metric-card .label {{
        font-size: 13px;
        color: {COLORS['text_secondary']};
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }}
    .metric-card .value {{
        font-size: 32px;
        font-weight: 700;
        color: {COLORS['text_primary']};
    }}
    .metric-card .value.blue {{ color: {COLORS['industrial_blue']}; }}
    .metric-card .value.orange {{ color: {COLORS['alert_orange']}; }}
    .metric-card .value.green {{ color: {COLORS['success_green']}; }}
    .metric-card .value.red {{ color: {COLORS['danger_red']}; }}

    /* ── 告警行 ──────────────────────────── */
    .alert-row {{
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 8px;
        border-left: 4px solid;
    }}
    .alert-row.level-一般 {{
        background: #ffa50215;
        border-left-color: #ffa502;
    }}
    .alert-row.level-严重 {{
        background: #ff6b3515;
        border-left-color: #ff6b35;
    }}
    .alert-row.level-紧急 {{
        background: #ff475715;
        border-left-color: #ff4757;
    }}

    /* ── 按钮 ─────────────────────────────── */
    .stButton>button {{
        background: linear-gradient(135deg, {COLORS['industrial_blue']}, #0099cc);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }}
    .stButton>button:hover {{
        background: linear-gradient(135deg, #0099cc, {COLORS['industrial_blue']});
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
    }}

    /* ── 通用工具 ─────────────────────────── */
    .section-title {{
        font-size: 22px;
        font-weight: 700;
        color: {COLORS['industrial_blue']};
        margin: 20px 0 12px 0;
        padding-bottom: 8px;
        border-bottom: 2px solid {COLORS['industrial_blue']}33;
    }}
    .section-subtitle {{
        font-size: 15px;
        color: {COLORS['text_secondary']};
        margin-bottom: 16px;
    }}

    /* ── 数据表格 ─────────────────────────── */
    .stDataFrame {{
        border: 1px solid #2a2a4a;
        border-radius: 8px;
    }}

    /* ── 隐藏默认 header / footer ─────── */
    header[data-testid="stHeader"] {{
        background: {COLORS['bg_dark']};
    }}
    footer {{ visibility: hidden; }}

    /* ── 标签/徽章 ───────────────────────── */
    .badge {{
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
    }}
    .badge-green  {{ background: {COLORS['success_green']}22; color: {COLORS['success_green']}; }}
    .badge-orange {{ background: {COLORS['alert_orange']}22; color: {COLORS['alert_orange']}; }}
    .badge-red    {{ background: {COLORS['danger_red']}22; color: {COLORS['danger_red']}; }}

    /* ── 动画脉冲 (告警) ────────────────── */
    @keyframes pulse-alert {{
        0%   {{ box-shadow: 0 0 0 0 rgba(255, 71, 87, 0.5); }}
        70%  {{ box-shadow: 0 0 0 15px rgba(255, 71, 87, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(255, 71, 87, 0); }}
    }}
    .pulse-alert {{
        animation: pulse-alert 1.5s infinite;
    }}

    /* ── 上传区 ───────────────────────────── */
    .stFileUploader>section {{
        background: {COLORS['bg_card']};
        border: 2px dashed #2a2a4a;
        border-radius: 12px;
    }}
    .stFileUploader>section:hover {{
        border-color: {COLORS['industrial_blue']};
    }}

    /* ── 滚动条 ──────────────────────────── */
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: {COLORS['bg_dark']}; }}
    ::-webkit-scrollbar-thumb {{ background: #2a2a4a; border-radius: 3px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: {COLORS['industrial_blue']}; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_metric_card(label: str, value: str, color_class: str = "blue"):
    """渲染单个统计指标卡片"""
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value {color_class}">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def render_section_title(title: str, subtitle: str = ""):
    """渲染节标题"""
    html = f'<div class="section-title">{title}</div>'
    if subtitle:
        html += f'<div class="section-subtitle">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)
