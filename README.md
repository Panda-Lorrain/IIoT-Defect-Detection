# 工业互联网技术应用赛 - 参赛作品

## 基本信息

- 赛事：2026年广东省大学生计算机设计大赛 — 工业互联网技术应用赛
- 组别：本科组
- 队伍：未知人数

## 作品方向

基于 YOLOv8 的工业表面缺陷智能检测系统，覆盖数据采集、模型训练、边缘部署、可视化监控全链路。

## 技术栈

| 层次 | 技术 |
|------|------|
| 深度学习 | YOLOv8 (Ultralytics), PyTorch |
| 图像处理 | OpenCV, Pillow, Albumentations |
| 数据分析 | Pandas, NumPy, scikit-learn |
| 可视化 | Plotly, Matplotlib, Seaborn |
| Web应用 | Streamlit |
| 模型部署 | ONNX Runtime |
| 硬件 | NVIDIA RTX 4060 Laptop |

## 项目结构

```
E:\IIoT_Competition\
├── 01_data/                  # 数据集
│   ├── raw/                  # 原始数据（NEU-DET）
│   ├── processed/            # 增强后数据（YOLO格式）
│   └── annotations/          # 标注文件
├── 02_models/                # 模型
│   ├── configs/              # 训练配置YAML
│   ├── weights/              # 权重文件（git忽略）
│   └── logs/                 # 训练日志
├── 03_src/                   # 核心代码
│   ├── preprocess/           # 数据预处理/增强
│   ├── train/                # 训练/评估脚本
│   └── deploy/               # 导出/部署脚本
├── 04_app/                   # Streamlit Web应用
│   ├── pages/                # 各功能页面
│   ├── components/           # UI组件
│   └── assets/               # 静态资源
├── 05_docs/                  # 提交材料
│   ├── ppt/                  # PPT文件
│   └── video_script/         # 视频脚本
├── 06_outputs/               # 输出产物
│   ├── screenshots/          # 系统截图
│   └── reports/              # 训练报告
├── requirements.txt          # Python依赖
├── PLAN.md                   # 开发计划（本文档）
└── README.md                 # 项目说明
```

## 开发计划

详见 [PLAN.md](./PLAN.md)

## 运行说明

```bash
# 1. 创建环境
conda create -n iiot python=3.10 -y
conda activate iiot

# 2. 安装依赖
pip install -r requirements.txt

# 3. 下载并准备数据集
python 03_src/preprocess/01_download_data.py
python 03_src/preprocess/02_convert_yolo.py

# 4. 训练模型
python 03_src/train/train.py

# 5. 启动Web应用
streamlit run 04_app/app.py
```
