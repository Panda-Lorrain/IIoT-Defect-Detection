"""
页面5: 模型信息 — 多实验对比
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.config import COLORS, PATHS, MODEL_CONFIG, DEFECT_CLASSES
from utils.styles import render_section_title, render_metric_card
from utils.model_loader import is_model_available, _find_model_path, discover_experiments


# ── 辅助函数 ──────────────────────────────────────────

def _to_win_path(posix_path: str) -> str:
    """将 POSIX 路径转为 Windows 路径（供 Streamlit 在 Windows 读取文件）"""
    if posix_path.startswith("/mnt/"):
        drive = posix_path[5].upper()
        return drive + ":" + posix_path[6:]
    return posix_path


def _load_results_csv(csv_path: str) -> pd.DataFrame:
    """读取并清洗 results.csv"""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=[df.columns[0]])
    return df


def _plotly_dark_layout(title_x: str = "Epoch", title_y: str = "", height: int = 350) -> dict:
    """返回统一的 Plotly 深色主题 layout"""
    return dict(
        paper_bgcolor=COLORS["bg_card"],
        plot_bgcolor=COLORS["bg_card"],
        font=dict(color=COLORS["text_primary"], size=12),
        xaxis=dict(title=title_x, gridcolor="#2a2a4a"),
        yaxis=dict(title=title_y, gridcolor="#2a2a4a"),
        height=height,
        margin=dict(t=10, b=30, l=50, r=20),
        legend=dict(orientation="h", y=1.12),
    )


# ── 颜色调色板（多曲线区分） ──────────────────────────
_PALETTE = [
    "#00d4ff", "#ff6b35", "#00ff88", "#cc5de8", "#ffd93d",
    "#ff4757", "#6bcb77", "#4d96ff", "#ff922b", "#e056a0",
]


def _experiment_color(idx: int) -> str:
    return _PALETTE[idx % len(_PALETTE)]


# ── 页面主体 ──────────────────────────────────────────

def show():
    """渲染模型信息页面"""
    st.title("🤖 模型信息")
    st.markdown("---")

    # 发现所有实验
    experiments = discover_experiments()

    # ── 1. 模型架构说明 ──
    render_section_title("模型架构", "YOLOv8 — 轻量级目标检测模型系列")

    col_arch1, col_arch2 = st.columns([2, 1])

    with col_arch1:
        st.markdown("""
        **YOLOv8** 是 Ultralytics YOLO 系列的最新版本，提供从 nano 到 xlarge 多种规模。

        | 特性 | YOLOv8n | YOLOv8s |
        |------|---------|---------|
        | 参数量 | ~3.2M | ~11.2M |
        | FLOPs | ~8.7G | ~28.6G |
        | 骨干网络 | CSPDarknet (精简版) | CSPDarknet |
        | 检测头 | Decoupled Head | Decoupled Head |
        | 损失函数 | VFL + CIoU Loss | VFL + CIoU Loss |
        | 输入尺寸 | 640 × 640 | 640 × 640 |

        **检测类别 (NEU-DET 数据集):**
        """)

        for cls_id, info in DEFECT_CLASSES.items():
            st.markdown(
                f'<span style="color:{info["color"]}; font-size:18px;">●</span> '
                f'**{info["zh"]}** ({info["en"]}) — Class {cls_id}',
                unsafe_allow_html=True,
            )

    with col_arch2:
        render_metric_card("检测类别", f"{MODEL_CONFIG['num_classes']} 类", "blue")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        render_metric_card("输入尺寸", f"{MODEL_CONFIG['input_size']}×{MODEL_CONFIG['input_size']}", "blue")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        model_path = _find_model_path()
        model_status = "✅ 已加载" if model_path else "❌ 未找到"
        status_color = "green" if model_path else "red"
        if model_path:
            exp_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
            status_detail = f"{model_status}<br><small style='color:{COLORS['text_secondary']}'>{exp_name}</small>"
        else:
            status_detail = model_status

        st.markdown(f"""
        <div class="metric-card">
            <div class="label">模型状态</div>
            <div class="value {status_color}">{status_detail}</div>
        </div>
        """, unsafe_allow_html=True)

        if experiments:
            best_exp = max(experiments, key=lambda e: e["map50"])
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            render_metric_card("最佳 mAP@50", f"{best_exp['map50']:.3f}", "green")
            st.caption(f"来自 {best_exp['name']}")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2. 所有实验 mAP 对比表格 ──
    render_section_title("实验对比总览", f"共发现 {len(experiments)} 个训练实验")

    if not experiments:
        st.warning("未发现任何训练实验。请确保 02_models/logs/ 下存在包含 results.csv 的子目录。")
        st.info("预期路径: `E:/IIoT_Competition/02_models/logs/<experiment_name>/results.csv`")
        return

    # 构建对比表格
    table_rows = []
    for exp in experiments:
        table_rows.append({
            "实验名称": exp["name"],
            "mAP@50": f"{exp['map50']:.4f}",
            "mAP@50-95": f"{exp['map50_95']:.4f}",
            "权重": "✅" if exp["has_weights"] else "❌",
            "混淆矩阵": "✅" if os.path.isfile(exp["confusion_matrix"]) else "❌",
        })
    table_df = pd.DataFrame(table_rows)

    # 高亮最佳行
    best_idx = table_df["mAP@50"].astype(float).idxmax()

    # 使用 HTML 表格以支持高亮
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "mAP@50": st.column_config.TextColumn("mAP@50 ⬆"),
            "mAP@50-95": st.column_config.TextColumn("mAP@50-95"),
        },
    )
    st.caption(f"🏆 最佳实验: **{experiments[best_idx]['name']}** — mAP@50 = {experiments[best_idx]['map50']:.4f}")

    # ── mAP 对比柱状图 ──
    fig_bar = go.Figure()
    names = [e["name"] for e in experiments]
    map50_vals = [e["map50"] for e in experiments]
    map50_95_vals = [e["map50_95"] for e in experiments]

    fig_bar.add_trace(go.Bar(
        x=names, y=map50_vals,
        name="mAP@50",
        marker_color=_PALETTE[0],
        text=[f"{v:.3f}" for v in map50_vals],
        textposition="outside",
    ))
    fig_bar.add_trace(go.Bar(
        x=names, y=map50_95_vals,
        name="mAP@50-95",
        marker_color=_PALETTE[3],
        text=[f"{v:.3f}" for v in map50_95_vals],
        textposition="outside",
    ))
    fig_bar.update_layout(
        **_plotly_dark_layout(title_y="mAP", height=400),
        barmode="group",
        xaxis=dict(title="实验", tickangle=30, gridcolor="#2a2a4a"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 3. 训练曲线对比（下拉选择实验） ──
    render_section_title("训练曲线对比", "选择一个或多个实验查看训练过程")

    exp_names = [e["name"] for e in experiments]
    # 默认选中 mAP 最高的 3 个实验
    sorted_by_map = sorted(experiments, key=lambda e: e["map50"], reverse=True)
    default_selected = [e["name"] for e in sorted_by_map[:3]]

    selected_experiments = st.multiselect(
        "选择实验进行对比",
        options=exp_names,
        default=default_selected,
        key="exp_compare_select",
    )

    if not selected_experiments:
        st.info("请在上方选择至少一个实验查看训练曲线。")
    else:
        # 获取选中实验的数据
        selected_data = {}
        for exp in experiments:
            if exp["name"] in selected_experiments:
                try:
                    df = _load_results_csv(exp["csv_path"])
                    if len(df) > 0:
                        selected_data[exp["name"]] = df
                except Exception as e:
                    st.warning(f"读取 {exp['name']} 失败: {e}")

        if selected_data:
            col_loss, col_metric = st.columns(2)

            # ── 损失曲线 ──
            with col_loss:
                st.markdown("**损失曲线**")
                fig_loss = go.Figure()

                loss_cols = {
                    "train/box_loss": "Box Loss",
                    "train/cls_loss": "Cls Loss",
                    "train/dfl_loss": "DFL Loss",
                }

                for idx, (exp_name, df) in enumerate(selected_data.items()):
                    epochs = df["epoch"].values if "epoch" in df.columns else list(range(1, len(df) + 1))
                    color = _experiment_color(idx)

                    # 只绘制 box_loss 作为每条实验线的代表，用不同线型区分
                    for col_name, label in loss_cols.items():
                        if col_name in df.columns:
                            dash = "solid" if col_name == "train/box_loss" else ("dash" if col_name == "train/cls_loss" else "dot")
                            fig_loss.add_trace(go.Scatter(
                                x=epochs,
                                y=df[col_name].values,
                                name=f"{exp_name} — {label}",
                                mode="lines",
                                line=dict(color=color, width=2, dash=dash),
                            ))

                fig_loss.update_layout(**_plotly_dark_layout(title_y="Loss"))
                st.plotly_chart(fig_loss, use_container_width=True)

            # ── 精度指标曲线 ──
            with col_metric:
                st.markdown("**精度指标曲线**")
                fig_metric = go.Figure()

                metric_cols = {
                    "metrics/precision(B)": ("Precision", "solid"),
                    "metrics/recall(B)": ("Recall", "dash"),
                    "metrics/mAP50(B)": ("mAP@50", "solid"),
                    "metrics/mAP50-95(B)": ("mAP@50-95", "dot"),
                }

                for idx, (exp_name, df) in enumerate(selected_data.items()):
                    epochs = df["epoch"].values if "epoch" in df.columns else list(range(1, len(df) + 1))
                    color = _experiment_color(idx)

                    for col_name, (label, dash) in metric_cols.items():
                        if col_name in df.columns:
                            fig_metric.add_trace(go.Scatter(
                                x=epochs,
                                y=df[col_name].values,
                                name=f"{exp_name} — {label}",
                                mode="lines",
                                line=dict(color=color, width=2, dash=dash),
                            ))

                fig_metric.update_layout(**_plotly_dark_layout(title_y="Metric Value"))
                st.plotly_chart(fig_metric, use_container_width=True)

            # ── 4. 单实验详细指标 ──
            st.markdown("<br>", unsafe_allow_html=True)
            render_section_title("单实验详细指标", "选择一个实验查看最终训练指标")

            detail_exp_name = st.selectbox(
                "选择实验",
                options=selected_experiments,
                key="detail_exp_select",
            )

            if detail_exp_name in selected_data:
                df = selected_data[detail_exp_name]
                metric_display = {}
                metric_items = {
                    "metrics/precision(B)": "Precision",
                    "metrics/recall(B)": "Recall",
                    "metrics/mAP50(B)": "mAP@50",
                    "metrics/mAP50-95(B)": "mAP@50-95",
                }
                last_row = df.iloc[-1]
                for col_name, label in metric_items.items():
                    if col_name in df.columns:
                        val = last_row[col_name]
                        if pd.notna(val):
                            metric_display[label] = f"{float(val):.4f}"

                metric_df = pd.DataFrame(
                    list(metric_display.items()), columns=["指标", "值"]
                )

                col_detail1, col_detail2 = st.columns([1, 2])
                with col_detail1:
                    st.markdown(f"**{detail_exp_name}** — 共训练 {len(df)} 个 Epoch")
                    st.dataframe(metric_df, use_container_width=True, hide_index=True)

                with col_detail2:
                    # 单实验的 Loss + Metric 双轴图
                    fig_detail = go.Figure()
                    epochs = df["epoch"].values if "epoch" in df.columns else list(range(1, len(df) + 1))

                    # Loss (左轴)
                    for col_name, label in [
                        ("train/box_loss", "Box Loss"),
                        ("train/cls_loss", "Cls Loss"),
                        ("train/dfl_loss", "DFL Loss"),
                    ]:
                        if col_name in df.columns:
                            fig_detail.add_trace(go.Scatter(
                                x=epochs, y=df[col_name].values,
                                name=label, mode="lines",
                                line=dict(width=2),
                            ))

                    # mAP (右轴)
                    for col_name, label in [
                        ("metrics/mAP50(B)", "mAP@50"),
                        ("metrics/mAP50-95(B)", "mAP@50-95"),
                    ]:
                        if col_name in df.columns:
                            fig_detail.add_trace(go.Scatter(
                                x=epochs, y=df[col_name].values,
                                name=label, mode="lines",
                                line=dict(width=2, dash="dash"),
                                yaxis="y2",
                            ))

                    fig_detail.update_layout(
                        **_plotly_dark_layout(height=300),
                        yaxis2=dict(
                            title="mAP",
                            overlaying="y",
                            side="right",
                            gridcolor="#2a2a4a",
                            titlefont=dict(color=COLORS["text_secondary"]),
                            tickfont=dict(color=COLORS["text_secondary"]),
                        ),
                    )
                    st.plotly_chart(fig_detail, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 5. 混淆矩阵 ──
    render_section_title("混淆矩阵", "最佳模型的分类混淆矩阵")

    if experiments:
        # 让用户选择查看哪个实验的混淆矩阵
        cm_exp_names = [e["name"] for e in experiments if os.path.isfile(e["confusion_matrix"])]
        if cm_exp_names:
            # 默认选择 mAP 最高的实验
            best_cm = max(
                [e for e in experiments if os.path.isfile(e["confusion_matrix"])],
                key=lambda e: e["map50"],
            )
            default_cm_idx = cm_exp_names.index(best_cm["name"]) if best_cm["name"] in cm_exp_names else 0

            cm_selected = st.selectbox(
                "选择实验查看混淆矩阵",
                options=cm_exp_names,
                index=default_cm_idx,
                key="cm_exp_select",
            )

            # 查找对应的实验
            cm_exp = next(e for e in experiments if e["name"] == cm_selected)

            col_cm1, col_cm2 = st.columns(2)
            with col_cm1:
                st.markdown("**混淆矩阵**")
                cm_win = _to_win_path(cm_exp["confusion_matrix"])
                if os.path.isfile(cm_exp["confusion_matrix"]):
                    st.image(cm_win, use_column_width=True)
                else:
                    st.info("混淆矩阵图片不存在")

            with col_cm2:
                st.markdown("**归一化混淆矩阵**")
                if os.path.isfile(cm_exp["confusion_matrix_norm"]):
                    cm_norm_win = _to_win_path(cm_exp["confusion_matrix_norm"])
                    st.image(cm_norm_win, use_column_width=True)
                else:
                    st.info("归一化混淆矩阵图片不存在")
        else:
            st.info("暂无实验包含混淆矩阵图片。")
    else:
        st.info("暂无实验数据。")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 6. 推理性能指标 ──
    render_section_title("推理性能指标", "典型推理性能参考值 (YOLOv8n / YOLOv8s)")

    perf_data = {
        "指标": ["预处理", "推理 (GPU)", "推理 (CPU)", "后处理 (NMS)", "总延迟 (GPU)", "FPS (GPU)"],
        "YOLOv8n": ["~2.0ms", "~1.2ms", "~15.0ms", "~0.8ms", "~4.0ms", "~250"],
        "YOLOv8s": ["~2.5ms", "~2.5ms", "~28.0ms", "~1.0ms", "~6.0ms", "~165"],
    }
    perf_df = pd.DataFrame(perf_data)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)
