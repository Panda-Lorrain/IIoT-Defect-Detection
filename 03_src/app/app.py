#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
工业表面缺陷智能检测系统 — Streamlit 主入口
"""

import streamlit as st
import sys
import os

# 将项目根目录和 app 目录加入 path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from utils.config import PAGE_CONFIG, PAGES, COLORS
from utils.styles import inject_styles

# ── 页面配置 ──
st.set_page_config(**PAGE_CONFIG)

# ── 注入工业深色主题 CSS ──
inject_styles()

# ── 侧边栏导航 ──
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding: 20px 0;">
        <h2 style="color:{COLORS['industrial_blue']}; margin:0;">🏭 工业缺陷检测</h2>
        <p style="color:{COLORS['text_secondary']}; font-size:13px; margin:4px 0 0 0;">
            Industrial Defect Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page_keys = list(PAGES.keys())
    page_titles = [p["title"] for p in PAGES.values()]

    selected = st.radio(
        "导航",
        options=page_titles,
        label_visibility="collapsed",
        key="nav_radio",
    )

    # 根据 title 反查 key
    selected_key = page_keys[page_titles.index(selected)]

    st.markdown("---")
    st.markdown(f"""
    <div style="color:{COLORS['text_secondary']}; font-size:12px; padding:8px 0;">
        <div>YOLOv8 · NEU-DET</div>
        <div>RTX 4060 · CUDA 12.6</div>
    </div>
    """, unsafe_allow_html=True)


# ── 路由到对应页面 ──
def _load_page(name: str):
    """动态加载页面模块并调用 show()"""
    page_map = {
        "dashboard":  "pages.1_dashboard",
        "detection":  "pages.2_detection",
        "analytics":  "pages.3_analytics",
        "alerts":     "pages.4_alerts",
        "model_info": "pages.5_model_info",
        "deploy":     "pages.6_deploy",
    }
    module_name = page_map.get(name)
    if module_name:
        mod = __import__(module_name, fromlist=["show"])
        mod.show()
    else:
        st.error(f"未知页面: {name}")


_load_page(selected_key)
