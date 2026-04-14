# 工业表面缺陷智能检测系统

## 基本信息

- 赛事：2026年广东省大学生工业互联网技术应用赛（本科组）
- 方向：基于 YOLOv8 的钢材表面缺陷智能检测系统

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
├── 01_data/                  # 数据集
│   ├── downloads/            # 原始下载
│   ├── processed/            # YOLO格式（train 1440 + val 360）
│   ├── raw/                  # 原始文件
│   └── annotations/          # 标注文件
├── 02_models/                # 模型
│   ├── configs/dataset.yaml  # 数据集配置
│   ├── weights/              # best.pt, last.pt（git忽略）
│   └── logs/yolov8n_baseline/# 训练日志 + results.csv
├── 03_src/                   # 核心代码
│   ├── preprocess/           # 数据预处理（下载、YOLO格式转换）
│   ├── train/                # 训练、评估、推理、增强、调优、导出
│   └── app/                  # Streamlit 可视化应用
│       ├── app.py            # 主入口
│       ├── pages/            # 6个功能页面
│       └── utils/            # 配置、模拟数据、模型加载、样式
├── 06_outputs/               # 输出产物
│   ├── screenshots/          # 检测结果图
│   └── reports/              # 训练报告
├── requirements.txt
├── PLAN.md                   # 开发计划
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

# 4. 基线训练
python 03_src/train/train.py

# 5. 推理测试
python 03_src/train/predict.py

# 6. 启动可视化应用
streamlit run 03_src/app/app.py
```

## Phase 2 脚本

```bash
# 数据增强（1800 → ~6000）
python 03_src/train/augment.py

# 模型对比（YOLOv8n vs YOLOv8s）
python 03_src/train/compare_models.py

# 超参调优（3组实验）
python 03_src/train/tune.py

# ONNX 导出
python 03_src/train/export.py

# 推理速度测试
python 03_src/train/benchmark.py
```

## 开发计划

详见 [PLAN.md](./PLAN.md)
