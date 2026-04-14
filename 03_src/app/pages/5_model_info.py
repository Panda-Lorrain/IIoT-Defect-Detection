"""
页面5: 模型信息
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, PATHS, MODEL_CONFIG, DEFECT_CLASSES
from utils.styles import render_section_title, render_metric_card
from utils.model_loader import is_model_available, _find_model_path


def show():
    """渲染模型信息页面"""
    st.title("🤖 模型信息")
    st.markdown("---")

    # ── 模型架构说明 ──
    render_section_title("模型架构", "YOLOv8n — 轻量级目标检测模型")

    col_arch1, col_arch2 = st.columns([2, 1])

    with col_arch1:
        st.markdown("""
        **YOLOv8n** 是 Ultralytics YOLO 系列的 nano 版本，专为边缘部署和实时检测设计。

        | 特性 | 说明 |
        |------|------|
        | 骨干网络 | CSPDarknet (精简版) |
        | 检测头 | Decoupled Head (解耦头) |
        | 损失函数 | VFL + CIoU Loss |
        | 输入尺寸 | 640 × 640 |
        | 参数量 | ~3.2M |
        | FLOPs | ~8.7G |
        | 推理速度 | ~1.2ms (T4 GPU) |

        **检测类别 (NEU-DET 数据集):**
        """)

        for cls_id, info in DEFECT_CLASSES.items():
            st.markdown(
                f'<span style="color:{info["color"]}; font-size:18px;">●</span> '
                f'**{info["zh"]}** ({info["en"]}) — Class {cls_id}',
                unsafe_allow_html=True,
            )

    with col_arch2:
        render_metric_card("模型名称", MODEL_CONFIG["model_name"], "blue")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        render_metric_card("输入尺寸", f"{MODEL_CONFIG['input_size']}×{MODEL_CONFIG['input_size']}", "blue")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        render_metric_card("检测类别", f"{MODEL_CONFIG['num_classes']} 类", "orange")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        model_path = _find_model_path()
        model_status = "✅ 已加载" if model_path else "❌ 未找到"
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">模型状态</div>
            <div class="value {'green' if model_path else 'red'}">{model_status}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 训练曲线 ──
    render_section_title("训练曲线", "从训练日志中读取的训练指标变化")

    log_path = PATHS["training_log"]
    if os.path.isfile(log_path):
        try:
            # 读取 results.csv，过滤空行
            results_df = pd.read_csv(log_path)
            # 清理列名中的空格
            results_df.columns = results_df.columns.str.strip()
            results_df = results_df.dropna(subset=[results_df.columns[0]])

            epochs = results_df["epoch"].values if "epoch" in results_df.columns else range(1, len(results_df) + 1)

            col_loss, col_metric = st.columns(2)

            with col_loss:
                st.markdown("**损失曲线**")
                fig_loss = go.Figure()

                loss_cols = {
                    "train/box_loss": ("Box Loss", COLORS["industrial_blue"]),
                    "train/cls_loss": ("Cls Loss", COLORS["alert_orange"]),
                    "train/dfl_loss": ("DFL Loss", COLORS["success_green"]),
                }

                for col_name, (label, color) in loss_cols.items():
                    if col_name in results_df.columns:
                        fig_loss.add_trace(go.Scatter(
                            x=epochs,
                            y=results_df[col_name].values,
                            name=label,
                            mode="lines",
                            line=dict(color=color, width=2),
                        ))

                fig_loss.update_layout(
                    paper_bgcolor=COLORS["bg_card"],
                    plot_bgcolor=COLORS["bg_card"],
                    font=dict(color=COLORS["text_primary"], size=12),
                    xaxis=dict(title="Epoch", gridcolor="#2a2a4a"),
                    yaxis=dict(title="Loss", gridcolor="#2a2a4a"),
                    height=350,
                    margin=dict(t=10, b=30, l=50, r=20),
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_loss, use_container_width=True)

            with col_metric:
                st.markdown("**精度指标曲线**")
                fig_metric = go.Figure()

                metric_cols = {
                    "metrics/precision(B)": ("Precision", "#00d4ff"),
                    "metrics/recall(B)": ("Recall", "#ff6b35"),
                    "metrics/mAP50(B)": ("mAP@50", "#00ff88"),
                    "metrics/mAP50-95(B)": ("mAP@50-95", "#cc5de8"),
                }

                for col_name, (label, color) in metric_cols.items():
                    if col_name in results_df.columns:
                        fig_metric.add_trace(go.Scatter(
                            x=epochs,
                            y=results_df[col_name].values,
                            name=label,
                            mode="lines",
                            line=dict(color=color, width=2),
                        ))

                fig_metric.update_layout(
                    paper_bgcolor=COLORS["bg_card"],
                    plot_bgcolor=COLORS["bg_card"],
                    font=dict(color=COLORS["text_primary"], size=12),
                    xaxis=dict(title="Epoch", gridcolor="#2a2a4a"),
                    yaxis=dict(title="Metric Value", gridcolor="#2a2a4a"),
                    height=350,
                    margin=dict(t=10, b=30, l=50, r=20),
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(fig_metric, use_container_width=True)

            # ── 最终指标表格 ──
            st.markdown("<br>", unsafe_allow_html=True)
            render_section_title("最终训练指标", f"共训练 {len(results_df)} 个 Epoch")

            last_row = results_df.iloc[-1]
            metric_display = {}
            for col_name, (label, _) in metric_cols.items():
                if col_name in results_df.columns:
                    metric_display[label] = f"{last_row[col_name]:.4f}"

            metric_df = pd.DataFrame(
                list(metric_display.items()), columns=["指标", "值"]
            )
            st.dataframe(metric_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"读取训练日志失败: {e}")
    else:
        st.warning(f"训练日志文件不存在: {log_path}")
        st.info("请确保已运行模型训练，生成 results.csv 文件。")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 推理性能指标 ──
    render_section_title("推理性能指标", "典型推理性能参考值")

    perf_data = {
        "指标": ["预处理", "推理 (GPU)", "推理 (CPU)", "后处理 (NMS)", "总延迟 (GPU)", "FPS (GPU)"],
        "值": ["~2.0ms", "~1.2ms", "~15.0ms", "~0.8ms", "~4.0ms", "~250"],
    }
    perf_df = pd.DataFrame(perf_data)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)
