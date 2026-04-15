#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IIoT Competition - 可视化演示材料生成脚本
生成实验对比图、训练曲线图、Per-class AP 雷达图
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import glob

# ============================================================
# 配置
# ============================================================
# 项目根目录（Windows 路径）
if sys.platform == 'win32':
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
else:
    PROJECT_ROOT = '/mnt/e/IIoT_Competition'

LOGS_DIR = os.path.join(PROJECT_ROOT, '02_models', 'logs')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, '06_outputs', 'reports')

# 深色主题颜色
BG_COLOR = '#0e1117'
TEXT_COLOR = '#c9d1d9'
GRID_COLOR = '#21262d'
ACCENT_COLOR = '#f0f6fc'

# 配色方案
COLORS = {
    'blue':   '#00d4ff',
    'orange': '#ff6b35',
    'green':  '#00ff88',
    'purple': '#cc5de8',
    'yellow': '#ffd93d',
    'red':    '#ff4757',
}

# 实验数据（跳过 yolov8n_baseline 因为只有 1 epoch）
EXPERIMENTS = [
    ('yolov8n_cosine',    100, 0.743, 0.423),
    ('yolov8n_highres',    80, 0.679, 0.305),
    ('yolov8n_aug_mild',   54, 0.711, 0.394),
    ('yolov8n_augmented',  55, 0.734, 0.397),
    ('yolov8n_long',      143, 0.748, 0.423),
    ('yolov8s_baseline',   80, 0.749, 0.423),
    ('yolov8s_long',      150, 0.741, 0.411),
    ('yolov8s_aug',        84, 0.754, 0.421),
    ('yolov8s_noaug',      49, 0.545, 0.271),
]

# Per-class AP 数据（最佳模型 yolov8s_aug）
PER_CLASS_AP = {
    'crazing':        0.418,
    'inclusion':      0.824,
    'patches':        0.914,
    'pitted_surface': 0.804,
    'rolled_in_scale':0.662,
    'scratches':      0.904,
}

# ============================================================
# 字体与主题设置
# ============================================================
def setup_fonts():
    """设置中文字体"""
    # 尝试多种中文字体
    chinese_fonts = [
        'Microsoft YaHei',
        'SimHei',
        'STHeiti',
        'WenQuanYi Micro Hei',
        'Noto Sans CJK SC',
    ]
    
    available_fonts = set([f.name for f in font_manager.fontManager.ttflist])
    
    selected_font = None
    for font_name in chinese_fonts:
        if font_name in available_fonts:
            selected_font = font_name
            break
    
    if selected_font:
        plt.rcParams['font.sans-serif'] = [selected_font, 'DejaVu Sans']
        print(f"[INFO] 使用字体: {selected_font}")
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        print("[WARN] 未找到中文字体，使用 DejaVu Sans")
    
    plt.rcParams['axes.unicode_minus'] = False


def apply_dark_theme():
    """应用深色主题"""
    plt.rcParams.update({
        'figure.facecolor': BG_COLOR,
        'axes.facecolor': BG_COLOR,
        'axes.edgecolor': GRID_COLOR,
        'axes.labelcolor': TEXT_COLOR,
        'text.color': TEXT_COLOR,
        'xtick.color': TEXT_COLOR,
        'ytick.color': TEXT_COLOR,
        'grid.color': GRID_COLOR,
        'grid.alpha': 0.5,
        'legend.facecolor': '#161b22',
        'legend.edgecolor': GRID_COLOR,
        'savefig.facecolor': BG_COLOR,
        'savefig.edgecolor': BG_COLOR,
    })


# ============================================================
# 图表 1: 实验对比柱状图
# ============================================================
def plot_experiment_comparison():
    """生成所有实验的 mAP50 和 mAP50-95 对比柱状图"""
    print("\n[1/3] 生成实验对比柱状图 ...")
    
    names = [exp[0].replace('_', '\n') for exp in EXPERIMENTS]
    map50 = [exp[2] for exp in EXPERIMENTS]
    map50_95 = [exp[3] for exp in EXPERIMENTS]
    x = np.arange(len(names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    bars1 = ax.bar(x - width/2, map50, width, label='mAP50',
                   color=COLORS['blue'], edgecolor='none', alpha=0.9, zorder=3)
    bars2 = ax.bar(x + width/2, map50_95, width, label='mAP50-95',
                   color=COLORS['orange'], edgecolor='none', alpha=0.9, zorder=3)
    
    # 在柱子上方标注数值
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, color=COLORS['blue'],
                    fontweight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, color=COLORS['orange'],
                    fontweight='bold')
    
    # 标注最佳模型
    best_idx = np.argmax(map50)
    ax.annotate('★ Best', xy=(x[best_idx], map50[best_idx]),
                xytext=(0, 20), textcoords="offset points",
                ha='center', va='bottom', fontsize=11, color=COLORS['yellow'],
                fontweight='bold')
    
    ax.set_xlabel('实验名称', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel('指标值', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title('IIoT 钢材缺陷检测 — 实验结果对比', fontsize=18, fontweight='bold',
                 pad=20, color=ACCENT_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, ha='center')
    ax.legend(fontsize=12, loc='upper left')
    ax.set_ylim(0, 0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.3, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 添加副标题
    fig.text(0.5, 0.01,
             '数据集: NEU-DET 钢材缺陷  |  模型: YOLOv8n/s  |  最佳: yolov8s_aug (mAP50=0.754)',
             ha='center', fontsize=10, color='#8b949e', style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    
    out_path = os.path.join(OUTPUT_DIR, 'experiment_comparison.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> 已保存: {out_path}")


# ============================================================
# 图表 2: 最佳模型训练曲线
# ============================================================
def plot_best_model_curves():
    """读取 yolov8s_aug 的 results.csv，绘制 loss 和 mAP 曲线"""
    print("\n[2/3] 生成最佳模型训练曲线 ...")
    
    csv_path = os.path.join(LOGS_DIR, 'yolov8s_aug', 'results.csv')
    if not os.path.exists(csv_path):
        print(f"  [ERROR] 未找到: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    # 清理列名（去除空格）
    df.columns = [c.strip() for c in df.columns]
    epochs = df['epoch'].values
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('最佳模型训练曲线 — yolov8s_aug',
                 fontsize=20, fontweight='bold', color=ACCENT_COLOR, y=0.98)
    
    plot_configs = [
        # (ax, title, y_label, data_cols, colors)
        (axes[0, 0], '训练 Loss', 'Loss', 
         ['train/box_loss', 'train/cls_loss', 'train/dfl_loss'],
         [COLORS['blue'], COLORS['orange'], COLORS['green']],
         ['Box Loss', 'Cls Loss', 'DFL Loss']),
        
        (axes[0, 1], '验证 Loss', 'Loss',
         ['val/box_loss', 'val/cls_loss', 'val/dfl_loss'],
         [COLORS['blue'], COLORS['orange'], COLORS['green']],
         ['Box Loss', 'Cls Loss', 'DFL Loss']),
        
        (axes[1, 0], '精度 / 召回率', '值',
         ['metrics/precision(B)', 'metrics/recall(B)'],
         [COLORS['purple'], COLORS['yellow']],
         ['Precision', 'Recall']),
        
        (axes[1, 1], 'mAP 指标', 'mAP',
         ['metrics/mAP50(B)', 'metrics/mAP50-95(B)'],
         [COLORS['blue'], COLORS['red']],
         ['mAP50', 'mAP50-95']),
    ]
    
    for ax, title, ylabel, cols, colors, labels in plot_configs:
        for col, color, label in zip(cols, colors, labels):
            if col in df.columns:
                ax.plot(epochs, df[col].values, color=color, linewidth=2,
                        label=label, alpha=0.9)
        
        ax.set_title(title, fontsize=14, fontweight='bold', color=ACCENT_COLOR, pad=10)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=10, loc='best')
        ax.grid(linestyle='--', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    # 在 mAP 图上标注最终值
    ax_map = axes[1, 1]
    for col, color in zip(['metrics/mAP50(B)', 'metrics/mAP50-95(B)'],
                          [COLORS['blue'], COLORS['red']]):
        if col in df.columns:
            final_val = df[col].values[-1]
            final_ep = epochs[-1]
            ax_map.annotate(f'{final_val:.3f}',
                           xy=(final_ep, final_val),
                           xytext=(-40, 10), textcoords="offset points",
                           fontsize=10, color=color, fontweight='bold',
                           arrowprops=dict(arrowstyle='->', color=color, lw=1.5))
    
    fig.text(0.5, 0.01,
             f'训练轮次: {len(epochs)} epochs  |  最终 mAP50={df["metrics/mAP50(B)"].values[-1]:.3f}  '
             f'mAP50-95={df["metrics/mAP50-95(B)"].values[-1]:.3f}',
             ha='center', fontsize=11, color='#8b949e', style='italic')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    out_path = os.path.join(OUTPUT_DIR, 'best_model_curves.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> 已保存: {out_path}")


# ============================================================
# 图表 3: Per-class AP 雷达图
# ============================================================
def plot_per_class_radar():
    """生成各类别 AP 对比的雷达图"""
    print("\n[3/3] 生成 Per-class AP 雷达图 ...")
    
    categories = list(PER_CLASS_AP.keys())
    values = list(PER_CLASS_AP.values())
    N = len(categories)
    
    # 中文标签映射
    label_map = {
        'crazing':         '龟裂\nCrazing',
        'inclusion':       '夹杂\nInclusion',
        'patches':         '斑块\nPatches',
        'pitted_surface':  '麻面\nPitted',
        'rolled_in_scale': '氧化铁皮\nRolled',
        'scratches':       '划痕\nScratches',
    }
    
    # 计算角度
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]  # 闭合
    angles += [angles[0]]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    
    # 绘制填充区域
    class_colors = [
        COLORS['red'],    # crazing
        COLORS['blue'],   # inclusion
        COLORS['green'],  # patches
        COLORS['purple'], # pitted_surface
        COLORS['orange'], # rolled_in_scale
        COLORS['yellow'], # scratches
    ]
    
    # 绘制主区域
    ax.fill(angles, values_plot, alpha=0.15, color=COLORS['blue'])
    ax.plot(angles, values_plot, linewidth=2.5, color=COLORS['blue'],
            linestyle='-', marker='o', markersize=8, zorder=5)
    
    # 在每个点旁标注数值和颜色
    for i, (angle, val, color) in enumerate(zip(angles[:-1], values, class_colors)):
        ax.plot(angle, val, 'o', markersize=10, color=color, zorder=6,
                markeredgecolor='white', markeredgewidth=1.5)
        # 数值标注
        offset_r = 0.08
        ax.annotate(f'{val:.3f}',
                    xy=(angle, val),
                    xytext=(angle, val + offset_r),
                    fontsize=11, fontweight='bold', color=color,
                    ha='center', va='center',
                    zorder=7)
    
    # 设置刻度标签
    labels = [label_map.get(c, c) for c in categories]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, fontweight='bold', color=TEXT_COLOR)
    
    # 设置径向刻度
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'],
                       fontsize=9, color='#8b949e')
    
    # 网格线样式
    ax.spines['polar'].set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle='--', alpha=0.5)
    
    # 添加平均 AP 环形参考线
    mean_ap = np.mean(values)
    ax.plot(angles, [mean_ap] * len(angles), '--', color=COLORS['yellow'],
            linewidth=1.5, alpha=0.6, label=f'mAP50 = {mean_ap:.3f}')
    
    ax.set_title('各类别检测性能 — yolov8s_aug\nPer-class AP (mAP50)',
                 fontsize=18, fontweight='bold', color=ACCENT_COLOR,
                 pad=30, y=1.08)
    
    # 图例
    legend = ax.legend(loc='lower right', fontsize=12,
                       bbox_to_anchor=(1.15, -0.05))
    legend.get_frame().set_facecolor('#161b22')
    legend.get_frame().set_edgecolor(GRID_COLOR)
    
    # 底部统计信息
    fig.text(0.5, 0.02,
             f'平均 AP: {mean_ap:.3f}  |  最高: scratches ({values[5]:.3f})  '
             f'|  最低: crazing ({values[0]:.3f})',
             ha='center', fontsize=11, color='#8b949e', style='italic')
    
    plt.tight_layout(rect=[0, 0.04, 1, 1.0])
    
    out_path = os.path.join(OUTPUT_DIR, 'per_class_radar.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> 已保存: {out_path}")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("  IIoT Competition - 可视化演示材料生成")
    print("=" * 60)
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 设置字体和主题
    setup_fonts()
    apply_dark_theme()
    
    # 生成三张图
    plot_experiment_comparison()
    plot_best_model_curves()
    plot_per_class_radar()
    
    print("\n" + "=" * 60)
    print("  所有图表生成完成！")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
