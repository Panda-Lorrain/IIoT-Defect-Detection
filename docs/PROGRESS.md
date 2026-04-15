# IIoT项目进度记录

## 最后更新: 2026-04-15 09:41

## Phase 1 ✅ 完成
- 数据集: NEU-DET, 6类, 1440+360, YOLO格式
- YOLOv8n基线: 50ep, mAP@0.5=0.754, mAP@0.5:0.95=0.426
- 最弱类: crazing (0.387), 最强: scratches (0.919)
- Streamlit 6页应用完成
- 6类缺陷推理结果图
- Git commit: 978e80a

## Phase 2 部分完成
### ✅ 已完成
- 数据增强: 1440→6000张, Albumentations 12种策略
- augment.py bug修复: class id浮点→整数 (3处)
- 增强训练: YOLOv8n 55/80ep (early stop), mAP@0.5=0.744
- 所有脚本API修复: box.m50→box.map50, box.m5095→box.map
- 所有脚本路径修复: 增强数据集yaml路径
- compare_models.py epochs改为80
- 文档: PROJECT_REPORT.md, PPT_SCRIPT.md, 提交清单.md, requirements.txt

### 增强训练结果 (mAP@0.5=0.744, 低于基线0.754)
| 类别 | 基线 | 增强 | 变化 |
|------|------|------|------|
| crazing | 0.387 | 0.327 | ▼ |
| inclusion | 0.810 | 0.785 | ▼ |
| patches | 0.912 | 0.901 | ▼ |
| pitted_surface | 0.801 | 0.830 | ▲ |
| rolled_in_scale | 0.697 | 0.705 | ▲ |
| scratches | 0.919 | 0.916 | ▼ |

### ⏳ 待执行
- YOLOv8n vs YOLOv8s 对比训练
- 超参调优 (3组实验)
- ONNX导出 + Benchmark
- 迭代优化 (目标 mAP@0.5 >= 0.80)

## Phase 3 ⏳ 待开始
- Streamlit联调测试 (用真实权重)
- 模拟工业数据

## Phase 4 部分完成
- ✅ docs/PROJECT_REPORT.md (554行)
- ✅ docs/PPT_SCRIPT.md (551行)
- ✅ docs/提交清单.md
- ✅ docs/项目进度报告.docx (42KB, 7章节完整报告)
- ✅ requirements.txt
- ⏳ 答辩PPT
- ⏳ 演示视频

## 当前最优模型
- 基线 YOLOv8n: mAP@0.5=0.754
- 权重: 02_models/weights/best.pt (6.0MB)

## 关键经验
1. workers=0 必须，否则Windows page file错误
2. 离线增强+在线增强叠加可能过增强，导致指标下降
3. Ultralytics API: box.map50 不是 box.m50
4. crazing是最难检测的类别，需要专门优化策略

## 代码统计
- 32个文件, 6738行代码
- Streamlit应用: 13文件, 1363行
- 训练脚本: 10文件, 2764行
- 文档: 7文件, 1563行
