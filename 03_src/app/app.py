#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
工业表面缺陷智能检测系统 — Streamlit 主入口
"""

import streamlit as st
import sys
import os
import importlib.util

# 将项目根目录和 app 目录加入 path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from utils.config import PAGE_CONFIG, PAGES, COLORS
from utils.styles import inject_styles


def _model_ok() -> bool:
    """快速检查模型是否可用"""
    from utils.model_loader import is_model_available
    try:
        return is_model_available()
    except Exception:
        return False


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

    # ── 系统信息 ──
    model_status = "✅ 已加载" if _model_ok() else "⚠️ 模拟模式"

    # 动态获取设备信息
    try:
        import torch
        if torch.cuda.is_available():
            device_info = torch.cuda.get_device_name(0)
        else:
            import platform
            device_info = f"CPU ({platform.processor()})"
    except ImportError:
        device_info = "CPU"

    # 动态获取最佳实验信息
    best_model_info = ""
    try:
        from utils.model_loader import discover_experiments
        experiments = discover_experiments()
        if experiments:
            best = max(experiments, key=lambda e: e["map50"])
            model_name = "YOLOv8s" if "yolov8s" in best["name"] else "YOLOv8n"
            best_model_info = f"{model_name} · mAP50={best['map50']:.3f}"
    except Exception:
        pass

    st.markdown(f"""
    <div style="color:{COLORS['text_secondary']}; font-size:12px; padding:8px 0;">
        <div>模型: {best_model_info or '未训练'}</div>
        <div>状态: {model_status}</div>
        <div>数据集: NEU-DET · 6类缺陷</div>
        <div>设备: {device_info}</div>
    </div>
    """, unsafe_allow_html=True)


# ── 页面模块映射 ──
_PAGE_FILES = {
    "dashboard":  "1_dashboard.py",
    "detection":  "2_detection.py",
    "analytics":  "3_analytics.py",
    "alerts":     "4_alerts.py",
    "model_info": "5_model_info.py",
    "deploy":     "6_deploy.py",
}


def _load_page(name: str):
    """通过 importlib 动态加载页面模块并调用 show()"""
    filename = _PAGE_FILES.get(name)
    if not filename:
        st.error(f"未知页面: {name}")
        return

    filepath = os.path.join(APP_DIR, "page_modules", filename)
    if not os.path.isfile(filepath):
        st.error(f"页面文件不存在: {filepath}")
        return

    try:
        spec = importlib.util.spec_from_file_location(
            f"page_modules.{name}", filepath,
            submodule_search_locations=[]
        )
        mod = importlib.util.module_from_spec(spec)
        # 注入全局路径
        if APP_DIR not in sys.path:
            sys.path.insert(0, APP_DIR)
        spec.loader.exec_module(mod)

        if hasattr(mod, "show"):
            mod.show()
        else:
            st.error(f"页面模块 {name} 缺少 show() 函数")
    except Exception as e:
        st.error(f"加载页面 '{name}' 时出错: {e}")
        with st.expander("📋 详细错误信息"):
            import traceback
            st.code(traceback.format_exc())


_load_page(selected_key)
