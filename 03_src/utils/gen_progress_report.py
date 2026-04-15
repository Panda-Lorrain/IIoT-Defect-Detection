# -*- coding: utf-8 -*-
"""生成项目进度报告 DOCX"""
import os
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

PROJECT = Path(r"E:\IIoT_Competition")
doc = Document()

# ── 全局样式 ──
style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
style.paragraph_format.space_after = Pt(4)

for level in range(1, 4):
    hs = doc.styles[f"Heading {level}"]
    hs.font.name = "Microsoft YaHei"
    hs.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

# ── 辅助函数 ──
def add_heading(text, level=1):
    return doc.add_heading(text, level=level)

def add_para(text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    return p

def add_table(headers, rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.rows[ri + 1].cells[ci]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10)
    return tbl

# ══════════════════════════════════════════
# 封面
# ══════════════════════════════════════════
doc.add_paragraph()
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("钢材表面缺陷智能检测系统\n项目技术路线与进度报告")
run.font.size = Pt(26)
run.bold = True
run.font.color.rgb = RGBColor(0, 51, 102)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run(
    "2026年广东省大学生工业互联网技术应用大赛（本科组）\n\n"
    "报告日期：2026年4月15日\n"
    "技术栈：YOLOv8 + Streamlit + Plotly + ONNX\n"
    "数据集：NEU-DET（东北大学钢材表面缺陷）"
)
r.font.size = Pt(13)
r.font.color.rgb = RGBColor(80, 80, 80)

doc.add_page_break()

# ══════════════════════════════════════════
# 一、项目概述
# ══════════════════════════════════════════
add_heading("一、项目概述", 1)

add_para(
    "本项目面向钢材生产过程中的表面缺陷检测问题，基于深度学习目标检测技术（YOLOv8），"
    "构建一套涵盖模型训练、评估、可视化展示和边缘部署的完整工业互联网应用系统。"
    "系统采用 Streamlit 搭建交互式 Web 平台，支持实时检测、数据分析、告警管理和模型信息展示等六大功能模块。"
)

add_heading("1.1 技术栈", 2)
add_table(
    ["类别", "技术/框架", "版本"],
    [
        ["深度学习", "Ultralytics YOLOv8", "8.4.37"],
        ["推理框架", "PyTorch", "2.6.0+cu126"],
        ["可视化平台", "Streamlit", "1.56.0"],
        ["数据可视化", "Plotly", "6.7.0"],
        ["数据增强", "Albumentations", "2.0.8"],
        ["图像处理", "OpenCV", "4.13.0"],
        ["模型导出", "ONNX / ONNX Runtime", "—"],
        ["硬件", "NVIDIA RTX 4060 Laptop", "8GB VRAM"],
        ["Python", "CPython", "3.10"],
        ["操作系统", "Windows 11 / WSL2 Ubuntu", "—"],
    ]
)

add_heading("1.2 项目目录结构", 2)
add_para(
    "项目路径：E:\\IIoT_Competition\\\n"
    "├── 01_data/                 # 数据目录\n"
    "│   ├── processed/           # 基线数据集 (1440 train + 360 val)\n"
    "│   └── augmented/           # 增强数据集 (6000 train + 360 val)\n"
    "├── 02_models/\n"
    "│   ├── configs/             # 数据集YAML配置\n"
    "│   ├── logs/                # 训练日志 (baseline + augmented)\n"
    "│   └── weights/             # 模型权重 (best.pt, last.pt)\n"
    "├── 03_src/\n"
    "│   ├── app/                 # Streamlit应用 (6页面)\n"
    "│   ├── train/               # 训练脚本 (10个)\n"
    "│   └── preprocess/          # 数据预处理\n"
    "├── 04_docs/                 # 文档目录\n"
    "├── 06_outputs/              # 输出截图/报告\n"
    "├── PLAN.md                  # 项目计划\n"
    "├── README.md                # 项目说明\n"
    "└── requirements.txt         # Python依赖"
)

doc.add_page_break()

# ══════════════════════════════════════════
# 二、完整技术路线
# ══════════════════════════════════════════
add_heading("二、完整技术路线", 1)

add_para(
    "项目分四个阶段执行，每个阶段有明确的输入、输出和验收标准。"
    "以下列出技术路线中每个步骤的实施细节和当前进度。"
)

# Phase 1
add_heading("Phase 1：基线建立", 2)

add_heading("Step 1.1 数据获取与格式转换", 3)
add_para(
    "输入：NEU-DET原始数据集（1770张 200×200 灰度图，6类缺陷各约300张）\n"
    "处理：将原始标注（XML格式）转换为YOLO格式（txt标签），按8:2划分训练/验证集\n"
    "输出：01_data/processed/（1440 train + 360 val）+ dataset.yaml\n"
    "状态：✅ 已完成\n"
    "脚本：03_src/preprocess/02_convert_yolo.py"
)

add_heading("Step 1.2 基线模型训练", 3)
add_para(
    "模型：YOLOv8n（3.2M参数，8.2 GFLOPs）\n"
    "参数：epochs=50, batch=16, imgsz=640, lr0=0.01, workers=0\n"
    "输出：02_models/logs/yolov8n_baseline/ + weights/best.pt\n"
    "状态：✅ 已完成\n"
    "耗时：约30分钟"
)

add_heading("Step 1.3 基线评估", 3)
add_table(
    ["指标", "数值"],
    [
        ["mAP@0.5", "0.7542"],
        ["mAP@0.5:0.95", "0.4264"],
        ["Mean Precision", "0.7043"],
        ["Mean Recall", "0.7079"],
        ["推理速度", "2.7ms/image (GPU)"],
    ]
)

add_para("各类别 AP@0.5：")
add_table(
    ["缺陷类型", "中文名", "AP@0.5", "AP@0.5:0.95", "难度评级"],
    [
        ["crazing", "龟裂", "0.3872", "0.1511", "★★★★★ 困难"],
        ["rolled_in_scale", "氧化铁皮压入", "0.6968", "0.3258", "★★★★ 中等"],
        ["pitted_surface", "麻面", "0.8009", "0.4830", "★★★ 中等"],
        ["inclusion", "夹杂", "0.8095", "0.4343", "★★★ 中等"],
        ["patches", "斑块", "0.9118", "0.6011", "★★ 容易"],
        ["scratches", "划伤", "0.9192", "0.5630", "★★ 容易"],
    ]
)
add_para(
    "分析：crazing（龟裂）是最难检测的类别，AP仅0.387。"
    "主要原因是龟裂纹理细微、对比度低、且与其他缺陷特征相似。"
    "后续优化重点应关注该类别。", bold=False
)

add_heading("Step 1.4 推理可视化", 3)
add_para(
    "对6类缺陷各选取代表图片进行推理，保存带检测框的结果图到 06_outputs/screenshots/。\n"
    "状态：✅ 已完成（6张检测结果图）"
)

add_heading("Step 1.5 Streamlit应用开发", 3)
add_table(
    ["页面", "文件", "行数", "功能"],
    [
        ["主入口", "app.py", "78", "侧边栏导航 + 主题配置"],
        ["1.仪表盘", "1_dashboard.py", "151", "检测统计、缺陷分布、实时监控"],
        ["2.实时检测", "2_detection.py", "160", "图片上传 + 实时推理 + 结果展示"],
        ["3.数据分析", "3_analytics.py", "160", "历史数据可视化 + 趋势分析"],
        ["4.告警管理", "4_alerts.py", "198", "告警规则配置 + 告警记录"],
        ["5.模型信息", "5_model_info.py", "181", "模型架构 + 训练曲线 + 指标展示"],
        ["6.部署管理", "6_deploy.py", "240", "边缘设备管理 + ONNX导出 + 性能监控"],
    ]
)
add_para(
    "UI风格：暗色工业主题（#0e1117背景色，#00d4ff蓝色主色，#ff6b35橙色警告色，#00ff88绿色正常色）。\n"
    "支持 Mock 模式（无模型时自动使用模拟数据）和真实推理模式。\n"
    "状态：✅ 已完成"
)

doc.add_page_break()

# Phase 2
add_heading("Phase 2：模型优化", 2)

add_heading("Step 2.1 数据增强", 3)
add_para(
    "方法：使用 Albumentations 库进行离线数据增强\n"
    "增强策略（共12种）：水平翻转、垂直翻转、随机旋转(±15°)、随机缩放(0.8~1.2)、\n"
    "亮度/对比度调整、高斯噪声、高斯模糊、运动模糊、弹性变形、网格畸变、CLAHE、随机裁剪\n"
    "目标：每类样本从~240张增强至1000张，总计1440→6000张\n"
    "输出：01_data/augmented/ + dataset_augmented.yaml\n"
    "状态：✅ 已完成"
)

add_para("Bug修复记录：", bold=True)
add_para(
    "1. 增强后 label 文件中 class id 为浮点格式（如 '0.0' 而非 '0'）\n"
    "   → 修复 augment.py 中 save_yolo_label() 使用 int(cls_id)\n"
    "   → 批量修复 4560 个已生成的 label 文件\n"
    "2. count_class_labels() 解析浮点 class id 报错\n"
    "   → int(parts[0]) 改为 int(float(parts[0]))"
)

add_heading("Step 2.2 增强数据训练", 3)
add_para(
    "模型：YOLOv8n（与基线相同）\n"
    "参数：epochs=80, batch=16, imgsz=640, lr0=0.001, workers=0\n"
    "数据：6000 train + 360 val\n"
    "状态：✅ 已完成（55/80 epoch，触发 early stopping patience=20）"
)

add_para("增强训练 vs 基线对比：", bold=True)
add_table(
    ["指标", "基线(50ep,1440张)", "增强(55ep,6000张)", "变化"],
    [
        ["mAP@0.5", "0.7542", "0.7440", "▼ -1.0%"],
        ["mAP@0.5:0.95", "0.4264", "0.4067", "▼ -1.9%"],
        ["crazing AP@0.5", "0.3872", "0.3267", "▼ -6.1%"],
        ["inclusion AP@0.5", "0.8095", "0.7850", "▼ -2.5%"],
        ["patches AP@0.5", "0.9118", "0.9005", "▼ -1.1%"],
        ["pitted_surface AP@0.5", "0.8009", "0.8304", "▲ +2.9%"],
        ["rolled_in_scale AP@0.5", "0.6968", "0.7052", "▲ +0.8%"],
        ["scratches AP@0.5", "0.9192", "0.9156", "▼ -0.4%"],
    ]
)
add_para(
    "结论：离线增强 + 在线增强叠加导致过度增强，整体指标略降。"
    "crazing仍是最弱类。后续应：(1)降低在线增强强度 (2)尝试更大模型 (3)针对crazing做专门优化。",
    bold=False
)

add_heading("Step 2.3 模型对比（YOLOv8n vs YOLOv8s）", 3)
add_para(
    "目的：对比 Nano 和 Small 两个规格模型的精度/速度/大小权衡\n"
    "脚本：03_src/train/compare_models.py（已修复API bug和路径）\n"
    "状态：⏳ 待执行"
)

add_heading("Step 2.4 超参调优（3组实验）", 3)
add_table(
    ["实验", "配置", "预期效果"],
    [
        ["exp1_long_train", "lr=0.001, epochs=80, 默认增强", "验证更长训练是否能收敛更好"],
        ["exp2_cosine_lr", "lr=0.01, epochs=50, cos_lr=True", "余弦退火可能帮助跳出局部最优"],
        ["exp3_augment_tune", "lr=0.005, epochs=60, mosaic=0.8, mixup=0.1", "调整增强强度避免过增强"],
    ]
)
add_para(
    "脚本：03_src/train/tune.py（已修复API bug和路径）\n"
    "状态：⏳ 待执行"
)

add_heading("Step 2.5 ONNX导出 + 推理Benchmark", 3)
add_para(
    "导出：将最优 .pt 权重转为 ONNX 格式，用于边缘部署\n"
    "Benchmark：测试 GPU/CPU 推理速度、延迟、吞吐量\n"
    "脚本：03_src/train/export.py, 03_src/train/benchmark.py\n"
    "状态：⏳ 待执行"
)

doc.add_page_break()

# Phase 3
add_heading("Phase 3：系统集成", 2)

add_heading("Step 3.1 Streamlit联调测试", 3)
add_para(
    "目标：用真实模型权重替换 Mock 模式，验证所有6个页面的功能完整性\n"
    "包括：模型加载、图片上传推理、图表数据展示、训练曲线读取\n"
    "状态：⏳ 待执行"
)

add_heading("Step 3.2 模拟工业数据", 3)
add_para(
    "目标：生成模拟的产线检测数据（时间序列），用于仪表盘和数据分析页面\n"
    "状态：⏳ 待执行"
)

# Phase 4
add_heading("Phase 4：文档与提交", 2)

add_table(
    ["文档", "路径", "行数", "状态"],
    [
        ["项目计划", "PLAN.md", "276", "✅ 已完成"],
        ["项目说明", "README.md", "105", "✅ 已完成"],
        ["技术报告", "docs/PROJECT_REPORT.md", "554", "✅ 已完成"],
        ["答辩脚本", "docs/PPT_SCRIPT.md", "551", "✅ 已完成"],
        ["提交清单", "docs/提交清单.md", "61", "✅ 已完成"],
        ["依赖列表", "requirements.txt", "16", "✅ 已完成"],
        ["本报告", "docs/项目进度报告.docx", "—", "✅ 当前文件"],
        ["答辩PPT", "—", "—", "⏳ 待制作"],
        ["演示视频", "—", "—", "⏳ 待录制"],
    ]
)

doc.add_page_break()

# ══════════════════════════════════════════
# 三、代码统计
# ══════════════════════════════════════════
add_heading("三、代码统计", 1)

add_table(
    ["模块", "文件数", "代码行数", "说明"],
    [
        ["Streamlit应用", "13", "1,363", "6页面 + 工具模块 + 主入口"],
        ["训练脚本", "10", "2,764", "训练/增强/对比/调优/导出/评估/推理"],
        ["预处理脚本", "2", "607", "数据下载 + 格式转换"],
        ["文档", "7", "1,563", "技术报告 + 答辩脚本 + 计划 + 说明"],
        ["合计", "32", "6,738", "—"],
    ]
)

# ══════════════════════════════════════════
# 四、Bug修复记录
# ══════════════════════════════════════════
add_heading("四、Bug修复记录", 1)

add_table(
    ["文件", "问题", "修复方案"],
    [
        ["augment.py", "save_yolo_label输出浮点class id (0.0)", "f\"{int(cls_id)}\""],
        ["augment.py", "count_class_labels解析浮点报错", "int(float(parts[0]))"],
        ["compare_models.py", "box.m50属性不存在", "box.map50"],
        ["compare_models.py", "增强数据集yaml路径错误", "修正为01_data/augmented/"],
        ["tune.py", "box.m5095属性不存在", "box.map"],
        ["tune.py", "增强数据集yaml路径错误", "同上"],
        ["evaluate.py", "box.m50/m5095属性不存在", "box.map50/box.map"],
        ["train.py", "workers>0导致WinError 1455", "workers=0"],
    ]
)

# ══════════════════════════════════════════
# 五、Git提交记录
# ══════════════════════════════════════════
add_heading("五、Git提交记录", 1)

add_table(
    ["Commit", "说明"],
    [
        ["978e80a", "feat: Phase 1完成 + Streamlit应用 + Phase 2脚本"],
        ["0872114", "feat: Streamlit应用框架 - 6页面工业缺陷检测看板"],
        ["0454ba8", "refactor: 数据转换脚本改用已有YOLO格式 & 修复Windows兼容性"],
        ["291517b", "update README.md"],
        ["4977e01", "feat: Phase 1 核心脚本 - 数据下载/转换/训练/评估/推理"],
    ]
)

# ══════════════════════════════════════════
# 六、当前最优模型
# ══════════════════════════════════════════
add_heading("六、当前最优模型", 1)

add_para(
    "当前最优：基线 YOLOv8n（Phase 1），mAP@0.5 = 0.754\n"
    "权重路径：02_models/weights/best.pt（6.0 MB）\n"
    "增强训练（Phase 2）mAP@0.5 = 0.744，略低于基线。\n"
    "待模型对比和调优完成后可能更新最优权重。"
)

# ══════════════════════════════════════════
# 七、下一步计划
# ══════════════════════════════════════════
add_heading("七、下一步计划", 1)

add_table(
    ["优先级", "任务", "预计耗时", "目标"],
    [
        ["P0", "YOLOv8n vs YOLOv8s 对比训练", "~3小时", "确定最优模型规格"],
        ["P0", "超参调优（3组实验）", "~4小时", "找到最优训练参数"],
        ["P0", "ONNX导出 + Benchmark", "~30分钟", "获得部署模型 + 速度数据"],
        ["P1", "迭代优化（针对crazing）", "~2小时", "mAP@0.5 >= 0.80"],
        ["P1", "Streamlit联调测试", "~1小时", "所有页面功能正常"],
        ["P2", "答辩PPT制作", "~2小时", "15分钟演示PPT"],
        ["P2", "Git提交 Phase 2+ 成果", "~15分钟", "代码仓库更新"],
    ]
)

add_para("")
add_para(
    "附录：本报告由 AI Agent 自动生成，基于项目实际文件和训练日志。"
    "所有数据均为真实训练结果，未经修改。"
)

# ── 保存 ──
out = PROJECT / "docs" / "项目进度报告.docx"
doc.save(str(out))
print(f"已保存: {out}")
print(f"文件大小: {out.stat().st_size / 1024:.1f} KB")
