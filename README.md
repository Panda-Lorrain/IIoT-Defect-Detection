# 工业表面缺陷智能检测系统

## 基本信息

- 赛事：2026年广东省大学生工业互联网技术应用赛（本科组）
- 方向：基于 YOLOv8 的钢材表面缺陷智能检测系统
- 数据集：NEU-DET（1800张 200×200 灰度图，6类缺陷）
- 最佳模型：**YOLOv8s_baseline**（mAP50=0.749, mAP50-95=0.423）

## 技术栈

| 层次 | 技术 |
|------|------|
| 深度学习 | YOLOv8 (Ultralytics 8.4), PyTorch 2.6 + CUDA 12.6 |
| 图像处理 | OpenCV, Pillow, Albumentations |
| 数据分析 | Pandas, NumPy |
| 可视化 | Plotly, Streamlit |
| 模型部署 | ONNX Runtime |
| 硬件 | NVIDIA RTX 4060 Laptop GPU (8GB) |

## 项目结构

```
E:\IIoT_Competition\
├── 01_data/                        # 数据集
│   ├── downloads/                  # 原始下载（NEU-DET.zip）
│   ├── raw/                        # 解压后原始文件
│   ├── processed/                  # YOLO格式（train 1440 + val 360）
│   └── augmented/                  # 增强数据（~6000 + 360）
├── 02_models/                      # 模型
│   ├── configs/dataset.yaml        # 数据集配置
│   ├── weights/                    # 最佳权重（best.pt 等）
│   └── logs/                       # 9个实验日志目录
│       ├── yolov8n_baseline/
│       ├── yolov8n_cosine/
│       ├── yolov8n_highres/
│       ├── yolov8n_aug_mild/
│       ├── yolov8n_augmented/
│       ├── yolov8n_long/
│       ├── yolov8s_baseline/       # ★ 最佳
│       ├── yolov8s_long/
│       └── yolov8s_aug/
├── 03_src/                         # 核心代码
│   ├── preprocess/                 # 数据预处理
│   │   ├── 01_download_data.py
│   │   └── 02_convert_yolo.py
│   ├── train/                      # 训练脚本
│   │   ├── train.py                # 基线训练
│   │   ├── predict.py              # 推理预测
│   │   ├── augment.py              # 数据增强
│   │   ├── compare_models.py       # 模型对比
│   │   ├── benchmark.py            # 推理速度测试
│   │   ├── tune.py                 # 超参调优
│   │   ├── phase3_optimize.py      # Phase3 优化
│   │   └── generate_plots.py       # 生成可视化图表
│   └── app/                        # Streamlit 可视化应用
│       ├── app.py                  # 主入口
│       ├── pages/                  # 6个功能页面
│       │   ├── 1_dashboard.py      # 仪表盘
│       │   ├── 2_detection.py      # 实时检测
│       │   ├── 3_analytics.py      # 数据分析
│       │   ├── 4_alerts.py         # 告警系统
│       │   ├── 5_model_info.py     # 模型信息
│       │   └── 6_deploy.py         # 部署管理
│       └── utils/                  # 配置、模型加载、样式
├── 06_outputs/                     # 输出产物
│   ├── reports/                    # 训练报告 + 可视化图表
│   └── screenshots/                # 检测结果图（6类各1张）
├── docs/                           # 文档
│   ├── PROJECT_REPORT.md           # 项目报告
│   ├── PPT_SCRIPT.md               # PPT 演讲稿
│   ├── PROGRESS.md                 # 开发进度
│   └── 提交清单.md                  # 提交检查清单
├── requirements.txt
├── PLAN.md                         # 开发计划
└── README.md
```

## 缺陷类别（NEU-DET 数据集）

| 编号 | 英文名 | 中文名 | 说明 |
|------|--------|--------|------|
| 0 | crazing | 龟裂 | 网状裂纹 |
| 1 | inclusion | 夹杂 | 非金属夹杂物 |
| 2 | patches | 斑块 | 表面色斑 |
| 3 | pitted_surface | 凹坑 | 点状凹坑 |
| 4 | rolled_in_scale | 氧化铁皮 | 轧入的氧化皮 |
| 5 | scratches | 划痕 | 线性划伤 |

共 1800 张 200×200 灰度图，每类 300 张，按 8:2 划分（train 1440 / val 360）。
增强后训练集约 6000 张。

## 实验结果（9组实验）

| 实验 | 模型 | Epochs | mAP50 | mAP50-95 | 备注 |
|------|------|--------|-------|----------|------|
| yolov8n_baseline | YOLOv8n | 1 | 0.300 | 0.124 | 被中断 |
| yolov8n_cosine | YOLOv8n | 100 | 0.743 | 0.423 | 余弦退火 |
| yolov8n_highres | YOLOv8n | 80 | 0.679 | 0.305 | 高分辨率 |
| yolov8n_aug_mild | YOLOv8n | 54 | 0.711 | 0.394 | 轻度增强 |
| yolov8n_augmented | YOLOv8n | 55 | 0.734 | 0.397 | 增强数据 |
| yolov8n_long | YOLOv8n | 143 | 0.737 | 0.412 | 长训练 |
| **yolov8s_baseline** | **YOLOv8s** | **80** | **0.749** | **0.423** | **★ 最佳** |
| yolov8s_long | YOLOv8s | 150 | 0.739 | 0.405 | 长训练 |
| yolov8s_aug | YOLOv8s | 60 | 0.746 | 0.409 | 增强数据 |

**关键发现：**
- YOLOv8s 整体优于 YOLOv8n，最佳 mAP50 达到 **0.749**
- 增强数据对小模型（YOLOv8n）提升明显（+0.034），对大模型提升有限
- 过长训练（150+ epochs）容易过拟合，80 epochs 已接近最优
- 余弦退火调度比默认线性衰减更稳定

## 运行说明

```bash
# 1. 激活环境
cd E:\IIoT_Competition
.venv\Scripts\activate

# 2. 安装依赖（如需）
python -m pip install -r requirements.txt

# 3. 数据准备（已完成，跳过）
python 03_src/preprocess/01_download_data.py
python 03_src/preprocess/02_convert_yolo.py

# 4. 训练
python 03_src/train/train.py              # 基线训练
python 03_src/train/augment.py            # 数据增强
python 03_src/train/compare_models.py     # 模型对比

# 5. 推理与评估
python 03_src/train/predict.py            # 推理预测
python 03_src/train/benchmark.py          # 速度测试

# 6. 生成报告图表
python 03_src/train/generate_plots.py

# 7. 启动可视化应用
streamlit run 03_src/app/app.py
```

## 开发计划

详见 [PLAN.md](./PLAN.md) | 进度见 [docs/PROGRESS.md](./docs/PROGRESS.md) | 报告见 [docs/PROJECT_REPORT.md](./docs/PROJECT_REPORT.md)
