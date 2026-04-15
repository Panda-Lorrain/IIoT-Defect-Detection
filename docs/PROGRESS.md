# IIoT项目进度记录

## 最后更新: 2026-04-15 20:27

## Phase 1 ✅ 完成
- 数据集: NEU-DET, 6类, 1440+360, YOLO格式
- YOLOv8n基线: 50ep, mAP@0.5=0.754, mAP@0.5:0.95=0.426
- 最弱类: crazing (0.387), 最强: scratches (0.919)
- Streamlit 6页应用完成
- 6类缺陷推理结果图
- Git commit: 978e80a

## Phase 2 ✅ 完成
### 数据增强
- 数据增强: 1440→6000张, Albumentations 12种策略
- augment.py bug修复: class id浮点→整数 (3处)
- 所有脚本API修复: box.m50→box.map50, box.m5095→box.map
- 所有脚本路径修复: 增强数据集yaml路径
- 文档: PROJECT_REPORT.md, PPT_SCRIPT.md, 提交清单.md, requirements.txt

### compare_models.py 对比实验结果
| 实验 | 模型 | Epochs | mAP50 | mAP50-95 | Precision | Recall |
|------|------|--------|-------|----------|-----------|--------|
| yolov8s_baseline | YOLOv8s | 80 | **0.749** | **0.423** | **0.718** | **0.704** |
| yolov8n_cosine | YOLOv8n | 100 | 0.743 | 0.429 | 0.705 | 0.700 |
| yolov8n_highres | YOLOv8n | 80 | 0.679 | 0.305 | 0.656 | 0.659 |
| yolov8n_aug_mild | YOLOv8n | 54(early) | 0.734 | 0.409 | 0.705 | 0.700 |

### 各类别AP对比 (mAP@0.5)
| 类别 | yolov8s_baseline | yolov8n_cosine | yolov8n_aug_mild |
|------|-----------------|----------------|------------------|
| crazing | **0.381** | 0.394 | 0.370 |
| inclusion | 0.807 | 0.805 | **0.814** |
| patches | 0.901 | 0.905 | **0.921** |
| pitted_surface | 0.784 | **0.792** | 0.758 |
| rolled_in_scale | **0.700** | 0.665 | 0.643 |
| scratches | **0.929** | 0.925 | 0.897 |

### 关键发现
1. **yolov8s_baseline 是当前最佳模型** (mAP50=0.749)
2. crazing 始终是最弱类别 (AP~0.38)，是主要瓶颈
3. 更大模型(yolov8s)比更小模型(yolov8n)只提升约1-2% mAP
4. 数据增强6000张没有显著提升，说明瓶颈在数据质量而非数量
5. yolov8n_highres (高分辨率)表现最差，可能因输入分辨率变化导致特征丢失
6. cosine学习率调度与默认调度效果接近

## Phase 3 ⏳ 进行中
### phase3_optimize.py 实验进度
| 实验 | 模型 | 状态 | Epochs | mAP50 | mAP50-95 |
|------|------|------|--------|-------|----------|
| yolov8n_augmented | YOLOv8n | ✅ 完成 | 55(early stop) | 0.734 | 0.397 |
| yolov8n_long | YOLOv8n | ✅ 完成 | 143 | 0.737 | 0.412 |
| yolov8s_long | YOLOv8s | ✅ 完成 | 150 | 0.739 | 0.405 |
| yolov8s_aug | YOLOv8s | ⏳ 运行中 | 60/150 | 0.737 | 0.403 |
| yolov8s_noaug | YOLOv8s | ⬜ 待运行 | - | - | - |

### 关键发现
- 长训练(150ep)出现过拟合迹象，未超越80ep基线
- Phase 3 所有已完成实验均未超越 Phase 2 的 yolov8s_baseline (0.749)
- 增强数据+长训练组合效果有限，进一步确认数据质量瓶颈

## Phase 4 部分完成
### ✅ 已完成
- docs/PROJECT_REPORT.md (554行)
- docs/PPT_SCRIPT.md (551行)
- docs/提交清单.md
- docs/项目进度报告.docx (42KB, 7章节完整报告)
- requirements.txt
- Streamlit应用完善:
  - 5_model_info.py 重写：多实验对比、训练曲线选择器、混淆矩阵展示
  - model_loader.py：自动发现最佳模型权重
  - config.py：可配置训练日志路径

### 📊 演示材料已生成
- experiment_comparison.png（实验对比柱状图）
- best_model_curves.png（最佳模型训练曲线）
- per_class_radar.png（各类别AP雷达图）

### ⏳ 待完成
- 答辩PPT
- 演示视频

## 当前最优模型
- **yolov8s_baseline**: mAP@0.5=0.749, mAP@0.5:0.95=0.423
- 权重: 02_models/weights/best.pt
- 80 epochs, Prec=0.718, Rec=0.704
- 最弱类: crazing (0.381), 最强类: scratches (0.929)

## 关键经验
1. workers=0 必须，否则Windows page file错误
2. 离线增强+在线增强叠加可能过增强，导致指标下降
3. Ultralytics API: box.map50 不是 box.m50
4. crazing是最难检测的类别，需要专门优化策略（高质量标注或针对性增强）
5. 数据量从1440→6000未见显著提升，瓶颈在数据质量而非数量
6. 更大模型(yolov8s vs yolov8n)提升有限(~1-2%)，性价比不高
7. 长训练(>100ep)在当前数据集上容易过拟合

## 代码统计
- 32个文件, 6738行代码
- Streamlit应用: 13文件, 1363行
- 训练脚本: 10文件, 2764行
- 文档: 7文件, 1563行
