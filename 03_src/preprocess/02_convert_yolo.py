#!/usr/bin/env python3
"""
02_convert_yolo.py
将 NEU-DET 的 Pascal VOC XML 标注转换为 YOLO txt 格式，按 8:2 划分 train/val，
生成 dataset.yaml 供 YOLOv8 使用。

输入：01_data/raw/NEU-DET/（images/ + annotations/）
输出：01_data/processed/（images/train, images/val, labels/train, labels/val）
配置：02_models/configs/dataset.yaml
"""

import os
import sys
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# ─── 项目根目录 ───────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # /mnt/e/IIoT_Competition

# ─── 路径配置 ─────────────────────────────────────────────────
RAW_IMAGES_DIR   = PROJECT_ROOT / "01_data" / "raw" / "NEU-DET" / "images"
RAW_ANNOT_DIR    = PROJECT_ROOT / "01_data" / "raw" / "NEU-DET" / "annotations"
PROCESSED_DIR    = PROJECT_ROOT / "01_data" / "processed"
DATASET_YAML     = PROJECT_ROOT / "02_models" / "configs" / "dataset.yaml"

# ─── 类别映射 ─────────────────────────────────────────────────
CLASS_MAP = {
    "crazing":         0,
    "inclusion":       1,
    "patches":         2,
    "pitted_surface":  3,
    "rolled-in_scale": 4,
    "scratches":       5,
}

CLASS_NAMES = {v: k for k, v in CLASS_MAP.items()}  # id -> name

# ─── 划分比例 ─────────────────────────────────────────────────
TRAIN_RATIO = 0.8
SEED = 42


def ensure_dirs():
    """创建输出目录结构"""
    for split in ("train", "val"):
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    DATASET_YAML.parent.mkdir(parents=True, exist_ok=True)


def parse_voc_xml(xml_path: Path):
    """
    解析单个 Pascal VOC XML 文件，返回图片宽高和对象列表。
    每个对象: (class_name, xmin, ymin, xmax, ymax)
    """
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        objects.append((name, xmin, ymin, xmax, ymax))

    return img_w, img_h, objects


def voc_to_yolo(img_w, img_h, xmin, ymin, xmax, ymax):
    """
    将 VOC 坐标 (xmin, ymin, xmax, ymax) 归一化为 YOLO 格式
    返回: (center_x, center_y, width, height)  均为 0~1 的比例值
    """
    # 限制边界
    xmin = max(0.0, xmin)
    ymin = max(0.0, ymin)
    xmax = min(float(img_w), xmax)
    ymax = min(float(img_h), ymax)

    dw = 1.0 / img_w
    dh = 1.0 / img_h

    center_x = (xmin + xmax) / 2.0 * dw
    center_y = (ymin + ymax) / 2.0 * dh
    w = (xmax - xmin) * dw
    h = (ymax - ymin) * dh

    return center_x, center_y, w, h


def convert_annotation(xml_path: Path, txt_path: Path):
    """
    读取 XML，写出对应的 YOLO txt 标注文件。
    格式：class_id center_x center_y width height（每行一个目标）
    返回: (写入目标数, 类别计数 dict)
    """
    img_w, img_h, objects = parse_voc_xml(xml_path)

    lines = []
    cls_count = defaultdict(int)
    for name, xmin, ymin, xmax, ymax in objects:
        if name not in CLASS_MAP:
            print(f"  [WARN] 未知类别 '{name}'，跳过 ({xml_path.name})")
            continue
        class_id = CLASS_MAP[name]
        cx, cy, w, h = voc_to_yolo(img_w, img_h, xmin, ymin, xmax, ymax)
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        cls_count[name] += 1

    with open(str(txt_path), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")

    return len(lines), cls_count


def gather_samples():
    """
    收集所有有效的样本（有 XML 标注文件的图片）。
    返回: [(stem, img_path, xml_path), ...]
    """
    samples = []
    if not RAW_IMAGES_DIR.exists():
        print(f"[ERROR] 图片目录不存在: {RAW_IMAGES_DIR}")
        sys.exit(1)
    if not RAW_ANNOT_DIR.exists():
        print(f"[ERROR] 标注目录不存在: {RAW_ANNOT_DIR}")
        sys.exit(1)

    # 遍历图片，查找对应 XML
    img_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    for img_file in sorted(RAW_IMAGES_DIR.iterdir()):
        if img_file.suffix.lower() not in img_extensions:
            continue
        xml_file = RAW_ANNOT_DIR / (img_file.stem + ".xml")
        if not xml_file.exists():
            print(f"  [WARN] 缺少标注: {xml_file.name}，跳过")
            continue
        samples.append((img_file.stem, img_file, xml_file))

    return samples


def split_dataset(samples):
    """
    按类别分层抽样，保证 train/val 中各类别比例一致。
    返回: train_samples, val_samples
    """
    # 按类别分组
    by_class = defaultdict(list)
    for stem, img_path, xml_path in samples:
        # 从文件名提取类别：crazing_1.jpg -> crazing
        parts = stem.rsplit("_", 1)
        class_name = parts[0] if parts[0] in CLASS_MAP else None
        if class_name is None:
            # 尝试从 XML 读取类别
            _, _, objects = parse_voc_xml(xml_path)
            if objects:
                class_name = objects[0][0]
            else:
                print(f"  [WARN] 无法确定类别: {stem}，跳过")
                continue
        by_class[class_name].append((stem, img_path, xml_path))

    train_samples = []
    val_samples = []

    for cls, items in by_class.items():
        random.shuffle(items)
        n_total = len(items)
        n_train = int(n_total * TRAIN_RATIO)
        train_items = items[:n_train]
        val_items = items[n_train:]

        train_samples.extend(train_items)
        val_samples.extend(val_items)

    # 打乱顺序
    random.shuffle(train_samples)
    random.shuffle(val_samples)

    return train_samples, val_samples


def process_split(samples, split_name, stats):
    """
    处理一个 split（train/val）：转换标注 + 复制图片。
    """
    img_dir = PROCESSED_DIR / "images" / split_name
    lbl_dir = PROCESSED_DIR / "labels" / split_name

    total_objects = 0
    for stem, img_path, xml_path in samples:
        # 转换标注
        txt_path = lbl_dir / (stem + ".txt")
        n_obj, cls_count = convert_annotation(xml_path, txt_path)
        total_objects += n_obj

        # 复制图片
        dst_img = img_dir / img_path.name
        shutil.copy2(str(img_path), str(dst_img))

        # 累计统计
        for cls_name, cnt in cls_count.items():
            stats[split_name][cls_name] += cnt

    return total_objects


def write_dataset_yaml():
    """生成 dataset.yaml 供 YOLOv8 使用"""
    content = f"""\
# NEU-DET 钢材表面缺陷检测数据集
# 自动生成 by 02_convert_yolo.py

path: {PROCESSED_DIR}          # 数据集根目录
train: images/train            # 训练集图片（相对于 path）
val: images/val                # 验证集图片（相对于 path）

# 类别数量
nc: {len(CLASS_MAP)}

# 类别名称（id -> name）
names:
"""
    for i in range(len(CLASS_MAP)):
        content += f"  {i}: {CLASS_NAMES[i]}\n"

    with open(str(DATASET_YAML), "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n[OK] dataset.yaml 已生成: {DATASET_YAML}")


def print_stats(train_samples, val_samples, stats):
    """打印统计信息"""
    print("\n" + "=" * 60)
    print("  NEU-DET 数据转换统计")
    print("=" * 60)

    n_train = len(train_samples)
    n_val = len(val_samples)
    n_total = n_train + n_val

    print(f"\n  总样本数:    {n_total}")
    print(f"  训练集:      {n_train}  ({n_train/n_total*100:.1f}%)")
    print(f"  验证集:      {n_val}  ({n_val/n_total*100:.1f}%)")

    print(f"\n  {'类别':<20s} {'train':>8s} {'val':>8s} {'total':>8s}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")
    for cls in sorted(CLASS_MAP.keys()):
        t = stats["train"][cls]
        v = stats["val"][cls]
        print(f"  {cls:<20s} {t:>8d} {v:>8d} {t+v:>8d}")

    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")
    total_t = sum(stats["train"].values())
    total_v = sum(stats["val"].values())
    print(f"  {'合计':<20s} {total_t:>8d} {total_v:>8d} {total_t+total_v:>8d}")
    print("=" * 60)


def main():
    print("=" * 60)
    print("  NEU-DET VOC -> YOLO 格式转换")
    print("=" * 60)

    # 设置随机种子
    random.seed(SEED)

    # 1. 创建目录
    print("\n[1/5] 创建输出目录...")
    ensure_dirs()

    # 2. 收集样本
    print("[2/5] 收集样本...")
    samples = gather_samples()
    print(f"  找到 {len(samples)} 个有效样本")

    if not samples:
        print("[ERROR] 没有找到有效样本，请检查数据目录")
        sys.exit(1)

    # 3. 划分数据集
    print("[3/5] 划分 train/val (8:2)...")
    train_samples, val_samples = split_dataset(samples)
    print(f"  train: {len(train_samples)}, val: {len(val_samples)}")

    # 4. 转换 + 复制
    print("[4/5] 转换标注 + 复制图片...")
    stats = {
        "train": defaultdict(int),
        "val":   defaultdict(int),
    }

    n_train_obj = process_split(train_samples, "train", stats)
    n_val_obj   = process_split(val_samples, "val", stats)
    print(f"  train: {len(train_samples)} 张图片, {n_train_obj} 个目标框")
    print(f"  val:   {len(val_samples)} 张图片, {n_val_obj} 个目标框")

    # 5. 生成 dataset.yaml
    print("[5/5] 生成 dataset.yaml...")
    write_dataset_yaml()

    # 打印统计
    print_stats(train_samples, val_samples, stats)

    print("\n[DONE] 全部转换完成！")
    print(f"  输出目录: {PROCESSED_DIR}")
    print(f"  配置文件: {DATASET_YAML}")


if __name__ == "__main__":
    main()
