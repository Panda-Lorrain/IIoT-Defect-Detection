#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
augment.py — 数据增强脚本
从 01_data/processed/ 读取 YOLO 格式数据，执行多种增强策略，
输出到 01_data/augmented/ 并生成 dataset_augmented.yaml。

增强策略：
  - 几何：水平翻转、垂直翻转、旋转±15°、仿射变换
  - 像素：亮度±20%、对比度±20%、高斯噪声 σ=10
  - 高级：Mosaic 4拼接、MixUp
目标：1800张 → ~6000张（训练集增强，验证集仅复制）

用法：
    python 03_src/train/augment.py
"""

import sys
import shutil
import random
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 03_src/train -> 03_src -> IIoT_Competition

PROCESSED_DIR  = PROJECT_ROOT / "01_data" / "processed"
AUGMENTED_DIR  = PROJECT_ROOT / "01_data" / "augmented"
CONFIGS_DIR    = PROJECT_ROOT / "02_models" / "configs"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled_in_scale", "scratches"]

# 增强参数
SEED = 42
TARGET_COUNT = 6000  # 目标训练集图片数


def check_dependencies():
    """检查必要的依赖库"""
    missing = []
    try:
        import albumentations
    except ImportError:
        missing.append("albumentations")

    try:
        import cv2
    except ImportError:
        missing.append("opencv-python")

    try:
        import numpy
    except ImportError:
        missing.append("numpy")

    try:
        import yaml
    except ImportError:
        missing.append("pyyaml")

    if missing:
        print("[ERROR] 缺少必要的依赖库:")
        for lib in missing:
            print(f"  - {lib}")
        print(f"\n请运行以下命令安装:")
        print(f"  python -m pip install {' '.join(missing)}")
        sys.exit(1)

    print("[INFO] 所有依赖库检查通过")


def count_class_labels(label_dir: Path) -> dict:
    """统计标签目录中每个类别的标注数量"""
    counts = {cls: 0 for cls in CLASSES}
    for lbl_file in label_dir.glob("*.txt"):
        lines = lbl_file.read_text(encoding="utf-8").strip().split("\n")
        for line in lines:
            parts = line.strip().split()
            if parts:
                cls_id = int(float(parts[0]))
                if 0 <= cls_id < len(CLASSES):
                    counts[CLASSES[cls_id]] += 1
    return counts


def get_class_from_filename(filename: str) -> str:
    """从文件名提取类别名（如 crazing_1 -> crazing）"""
    return filename.rsplit("_", 1)[0]


def collect_processed_data():
    """收集 processed 目录下的训练和验证数据"""
    train_img_dir = PROCESSED_DIR / "images" / "train"
    train_lbl_dir = PROCESSED_DIR / "labels" / "train"
    val_img_dir   = PROCESSED_DIR / "images" / "val"
    val_lbl_dir   = PROCESSED_DIR / "labels" / "val"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        if not d.exists():
            print(f"[ERROR] 目录不存在: {d}")
            print("请先运行数据准备脚本: python 03_src/preprocess/02_convert_yolo.py")
            sys.exit(1)

    # 收集训练集图片+标注对
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    train_pairs = []
    for img_file in sorted(train_img_dir.iterdir()):
        if img_file.suffix.lower() not in extensions:
            continue
        lbl_file = train_lbl_dir / (img_file.stem + ".txt")
        if lbl_file.exists():
            train_pairs.append((img_file, lbl_file))

    val_pairs = []
    for img_file in sorted(val_img_dir.iterdir()):
        if img_file.suffix.lower() not in extensions:
            continue
        lbl_file = val_lbl_dir / (img_file.stem + ".txt")
        if lbl_file.exists():
            val_pairs.append((img_file, lbl_file))

    print(f"[INFO] 训练集: {len(train_pairs)} 张")
    print(f"[INFO] 验证集: {len(val_pairs)} 张")

    return train_pairs, val_pairs


def copy_val_data(val_pairs):
    """复制验证集数据（不做增强）"""
    print("\n" + "-" * 40)
    print("  复制验证集数据")
    print("-" * 40)

    dst_img_dir = AUGMENTED_DIR / "images" / "val"
    dst_lbl_dir = AUGMENTED_DIR / "labels" / "val"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_file, lbl_file in val_pairs:
        shutil.copy2(img_file, dst_img_dir / img_file.name)
        shutil.copy2(lbl_file, dst_lbl_dir / lbl_file.name)

    print(f"  已复制 {len(val_pairs)} 张验证集图片")


def create_augmentation_pipelines():
    """创建多种增强管线"""
    try:
        import albumentations as A
    except ImportError:
        print("[ERROR] 缺少 albumentations 库")
        print("请运行: python -m pip install albumentations")
        sys.exit(1)

    pipelines = {}

    # 管线1：水平翻转
    pipelines["hflip"] = A.Compose([
        A.HorizontalFlip(p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线2：垂直翻转
    pipelines["vflip"] = A.Compose([
        A.VerticalFlip(p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线3：旋转 ±15°
    pipelines["rotate"] = A.Compose([
        A.Rotate(limit=15, p=1.0, border_mode=0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线4：仿射变换
    pipelines["affine"] = A.Compose([
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-10, 10), p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线5：亮度变化
    pipelines["brightness"] = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0, p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线6：对比度变化
    pipelines["contrast"] = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=0.2, p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线7：高斯噪声
    pipelines["noise"] = A.Compose([
        A.GaussNoise(var_limit=(10, 50), p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线8：亮度+对比度组合
    pipelines["bright_contrast"] = A.Compose([
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线9：旋转+亮度
    pipelines["rotate_bright"] = A.Compose([
        A.Rotate(limit=15, p=1.0, border_mode=0),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    # 管线10：水平翻转+噪声
    pipelines["hflip_noise"] = A.Compose([
        A.HorizontalFlip(p=1.0),
        A.GaussNoise(var_limit=(10, 30), p=1.0),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))

    return pipelines


def load_yolo_label(lbl_path: Path):
    """读取 YOLO 格式标注文件，返回 bboxes 和 class_labels"""
    bboxes = []
    class_labels = []
    text = lbl_path.read_text(encoding="utf-8").strip()
    if not text:
        return bboxes, class_labels
    for line in text.split("\n"):
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            bboxes.append([cx, cy, w, h])
            class_labels.append(cls_id)
    return bboxes, class_labels


def save_yolo_label(lbl_path: Path, bboxes, class_labels):
    """保存 YOLO 格式标注"""
    lines = []
    for cls_id, bbox in zip(class_labels, bboxes):
        lines.append(f"{int(cls_id)} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_augmentation(img, bboxes, class_labels, pipeline):
    """对单张图片应用增强管线，返回增强后的图片和有效标注"""
    try:
        result = pipeline(image=img, bboxes=bboxes, class_labels=class_labels)
        aug_img = result["image"]
        aug_bboxes = result["bboxes"]
        aug_labels = result["class_labels"]
        return aug_img, aug_bboxes, aug_labels
    except Exception as e:
        # 增强失败（如 bbox 过小）则返回 None
        return None, None, None


def mosaic_4(imgs_bboxes_labels):
    """Mosaic 4拼接：将4张图片拼接成一张"""
    import cv2
    import numpy as np

    images = []
    all_bboxes = []
    all_labels = []

    for img, bboxes, labels in imgs_bboxes_labels:
        images.append(img)
        all_bboxes.append(bboxes)
        all_labels.append(labels)

    if len(images) < 4:
        return None, None, None

    h, w = images[0].shape[:2]
    mosaic_img = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)

    # 4张图分别放到4个象限
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    result_bboxes = []
    result_labels = []

    for idx in range(4):
        x_off, y_off = positions[idx]
        mosaic_img[y_off:y_off+h, x_off:x_off+w] = images[idx]

        for bbox, label in zip(all_bboxes[idx], all_labels[idx]):
            # 将归一化坐标转换为新坐标系
            cx = (bbox[0] * w + x_off) / (w * 2)
            cy = (bbox[1] * h + y_off) / (h * 2)
            bw = bbox[2] / 2
            bh = bbox[3] / 2
            # 裁剪到合法范围
            cx = max(bw, min(1 - bw, cx))
            cy = max(bh, min(1 - bh, cy))
            result_bboxes.append([cx, cy, bbox[2], bbox[3]])
            result_labels.append(label)

    return mosaic_img, result_bboxes, result_labels


def mixup(img1, bboxes1, labels1, img2, bboxes2, labels2, alpha=0.4):
    """MixUp：将两张图片混合"""
    import numpy as np

    lam = np.random.beta(alpha, alpha)
    lam = max(0.3, min(0.7, lam))  # 限制混合比例范围

    mixed_img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
    mixed_bboxes = bboxes1 + bboxes2
    mixed_labels = labels1 + labels2

    return mixed_img, mixed_bboxes, mixed_labels


def augment_train_data(train_pairs, pipelines):
    """对训练集执行增强，保存到 augmented 目录"""
    import cv2

    dst_img_dir = AUGMENTED_DIR / "images" / "train"
    dst_lbl_dir = AUGMENTED_DIR / "labels" / "train"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    pipeline_names = list(pipelines.keys())
    num_pipelines = len(pipeline_names)

    print("\n" + "=" * 60)
    print("  开始数据增强")
    print("=" * 60)
    print(f"  原始训练集: {len(train_pairs)} 张")
    print(f"  增强管线数: {num_pipelines}")
    print(f"  目标数量  : ~{TARGET_COUNT} 张")
    print("=" * 60)

    # 1. 先复制所有原始图片
    print("\n[STEP 1] 复制原始训练集图片...")
    for img_file, lbl_file in train_pairs:
        shutil.copy2(img_file, dst_img_dir / img_file.name)
        shutil.copy2(lbl_file, dst_lbl_dir / lbl_file.name)
    print(f"  已复制 {len(train_pairs)} 张")

    # 2. 按管线逐一增强
    print("\n[STEP 2] 应用基本增强管线...")
    aug_count = len(train_pairs)  # 当前总数
    aug_id = 0

    for pipe_name in pipeline_names:
        pipe = pipelines[pipe_name]
        new_count = 0
        for img_file, lbl_file in train_pairs:
            if aug_count >= TARGET_COUNT:
                break
            img = cv2.imread(str(img_file))
            if img is None:
                continue
            bboxes, class_labels = load_yolo_label(lbl_file)
            if not bboxes:
                continue

            aug_img, aug_bboxes, aug_labels = apply_augmentation(img, bboxes, class_labels, pipe)
            if aug_img is None:
                continue

            aug_id += 1
            aug_name = f"aug_{pipe_name}_{aug_id}"
            cv2.imwrite(str(dst_img_dir / f"{aug_name}.jpg"), aug_img)
            save_yolo_label(dst_lbl_dir / f"{aug_name}.txt", aug_bboxes, aug_labels)
            new_count += 1
            aug_count += 1

        print(f"  {pipe_name}: 新增 {new_count} 张 (总计 {aug_count})")

        if aug_count >= TARGET_COUNT:
            print(f"  已达到目标数量 {TARGET_COUNT}，停止基本增强")
            break

    # 3. Mosaic 4拼接
    if aug_count < TARGET_COUNT:
        print("\n[STEP 3] Mosaic 4拼接增强...")
        mosaic_count = 0
        random.seed(SEED)
        indices = list(range(len(train_pairs)))

        while aug_count < TARGET_COUNT and mosaic_count < len(train_pairs):
            random.shuffle(indices)
            selected = [train_pairs[indices[i]] for i in range(min(4, len(indices)))]

            # 加载4张图
            imgs_data = []
            valid = True
            for img_file, lbl_file in selected:
                img = cv2.imread(str(img_file))
                if img is None:
                    valid = False
                    break
                bboxes, class_labels = load_yolo_label(lbl_file)
                if not bboxes:
                    valid = False
                    break
                imgs_data.append((img, bboxes, class_labels))

            if not valid or len(imgs_data) < 4:
                mosaic_count += 1
                continue

            mosaic_img, mosaic_bboxes, mosaic_labels = mosaic_4(imgs_data)
            if mosaic_img is None:
                mosaic_count += 1
                continue

            mosaic_count += 1
            aug_id += 1
            aug_name = f"aug_mosaic_{aug_id}"
            cv2.imwrite(str(dst_img_dir / f"{aug_name}.jpg"), mosaic_img)
            save_yolo_label(dst_lbl_dir / f"{aug_name}.txt", mosaic_bboxes, mosaic_labels)
            aug_count += 1

        print(f"  Mosaic: 新增 {mosaic_count} 张 (总计 {aug_count})")

    # 4. MixUp
    if aug_count < TARGET_COUNT:
        print("\n[STEP 4] MixUp 增强...")
        mixup_count = 0
        random.seed(SEED + 1)

        while aug_count < TARGET_COUNT and mixup_count < len(train_pairs) // 2:
            idx1, idx2 = random.sample(range(len(train_pairs)), 2)
            img_file1, lbl_file1 = train_pairs[idx1]
            img_file2, lbl_file2 = train_pairs[idx2]

            img1 = cv2.imread(str(img_file1))
            img2 = cv2.imread(str(img_file2))
            if img1 is None or img2 is None:
                continue

            bboxes1, labels1 = load_yolo_label(lbl_file1)
            bboxes2, labels2 = load_yolo_label(lbl_file2)
            if not bboxes1 or not bboxes2:
                continue

            # 确保 bboxes 是 list 类型
            mixed_img, mixed_bboxes, mixed_labels = mixup(
                img1, list(bboxes1), list(labels1),
                img2, list(bboxes2), list(labels2)
            )

            mixup_count += 1
            aug_id += 1
            aug_name = f"aug_mixup_{aug_id}"
            cv2.imwrite(str(dst_img_dir / f"{aug_name}.jpg"), mixed_img)
            save_yolo_label(dst_lbl_dir / f"{aug_name}.txt", mixed_bboxes, mixed_labels)
            aug_count += 1

        print(f"  MixUp: 新增 {mixup_count} 张 (总计 {aug_count})")

    print(f"\n[INFO] 增强完成，训练集总计 {aug_count} 张")
    return aug_count


def generate_augmented_yaml():
    """生成 dataset_augmented.yaml 配置文件"""
    import yaml

    aug_path = str(AUGMENTED_DIR.resolve()).replace("\\", "/")

    config = {
        "path": aug_path,
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASSES),
        "names": CLASSES,
    }

    yaml_path = CONFIGS_DIR / "dataset_augmented.yaml"
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    # 手动写文件以保证格式一致
    yaml_content = f"""# NEU-DET Augmented Dataset
# Auto-generated by augment.py
# Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

path: {aug_path}
train: images/train
val: images/val

nc: {len(CLASSES)}
names: {CLASSES}
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\n[INFO] 配置文件已生成: {yaml_path}")

    return str(yaml_path)


def print_class_comparison():
    """打印增强前后各类标注数量对比"""
    print("\n" + "=" * 60)
    print("  增强前后各类别标注数量对比")
    print("=" * 60)

    # 原始统计
    orig_counts = count_class_labels(PROCESSED_DIR / "labels" / "train")
    aug_counts = count_class_labels(AUGMENTED_DIR / "labels" / "train")

    print(f"\n  {'类别':<20s} {'原始':>8s} {'增强后':>8s} {'增长':>8s} {'倍率':>6s}")
    print("  " + "-" * 54)
    total_orig = 0
    total_aug = 0
    for cls in CLASSES:
        o = orig_counts.get(cls, 0)
        a = aug_counts.get(cls, 0)
        ratio = a / o if o > 0 else 0
        total_orig += o
        total_aug += a
        print(f"  {cls:<20s} {o:>8d} {a:>8d} {a-o:>8d} {ratio:>5.1f}x")

    total_ratio = total_aug / total_orig if total_orig > 0 else 0
    print("  " + "-" * 54)
    print(f"  {'合计':<20s} {total_orig:>8d} {total_aug:>8d} {total_aug-total_orig:>8d} {total_ratio:>5.1f}x")
    print("=" * 60)


def print_image_count_comparison(train_pairs, aug_train_count):
    """打印增强前后图片数量对比"""
    print("\n" + "=" * 60)
    print("  增强前后图片数量对比")
    print("=" * 60)
    print(f"  原始训练集图片: {len(train_pairs)}")
    print(f"  增强后训练集图片: {aug_train_count}")
    print(f"  增长量: {aug_train_count - len(train_pairs)}")
    print(f"  增长倍率: {aug_train_count / len(train_pairs):.1f}x")

    val_img_dir = AUGMENTED_DIR / "images" / "val"
    val_count = len(list(val_img_dir.glob("*")))
    print(f"\n  验证集图片: {val_count} (未增强)")
    print(f"  数据集总计: {aug_train_count + val_count}")
    print("=" * 60)


def main():
    print("\n" + "=" * 60)
    print("  数据增强脚本 — Phase 2")
    print("  NEU-DET 工业表面缺陷检测")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  项目根目录: {PROJECT_ROOT}")
    print("=" * 60 + "\n")

    # 1. 检查依赖
    check_dependencies()

    # 2. 收集原始数据
    train_pairs, val_pairs = collect_processed_data()

    # 3. 创建增强管线
    print("\n[INFO] 创建增强管线...")
    pipelines = create_augmentation_pipelines()
    print(f"  已创建 {len(pipelines)} 个增强管线:")
    for name in pipelines:
        print(f"    - {name}")

    # 4. 清理旧的增强目录
    if AUGMENTED_DIR.exists():
        print(f"\n[INFO] 清理旧的增强目录: {AUGMENTED_DIR}")
        shutil.rmtree(AUGMENTED_DIR)

    # 5. 复制验证集
    copy_val_data(val_pairs)

    # 6. 增强训练集
    random.seed(SEED)
    aug_train_count = augment_train_data(train_pairs, pipelines)

    # 7. 生成配置文件
    yaml_path = generate_augmented_yaml()

    # 8. 打印统计对比
    print_image_count_comparison(train_pairs, aug_train_count)
    print_class_comparison()

    print(f"\n[DONE] 数据增强完成!")
    print(f"  增强数据目录: {AUGMENTED_DIR}")
    print(f"  配置文件    : {yaml_path}")
    print(f"\n下一步: 使用增强数据训练模型")
    print(f"  修改 train.py 中的 DATASET_YAML 指向 dataset_augmented.yaml")
    print(f"  或运行: python 03_src/train/compare_models.py")


if __name__ == "__main__":
    main()
