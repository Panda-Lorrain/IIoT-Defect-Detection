#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_download_data.py
===================
下载 NEU-DET 钢材表面缺陷数据集（东北大学），解压到 01_data/raw/NEU-DET/。

功能：
  - 通过 GitHub 代理下载 NEU-DET 数据集（~300MB）
  - 断点续传：已下载则跳过
  - 已解压则跳过解压
  - 下载完成后打印数据集统计信息（类别、数量、文件列表）

使用方法：
  python 03_src/preprocess/01_download_data.py

NEU-DET 数据集说明：
  - 来源：东北大学钢材表面缺陷数据集
  - 规模：1800张 200x200 灰度图
  - 类别（6类）：
      crazing（龟裂）、inclusion（夹杂）、patches（斑块）、
      pitted_surface（凹坑）、rolled-in_scale（氧化铁皮）、scratches（划痕）
  - 每类：300张
  - 标注格式：Pascal VOC XML
"""

import os
import sys
import glob
import zipfile
import time
from collections import defaultdict
from pathlib import Path

try:
    import requests
except ImportError:
    print("[ERROR] 缺少 requests 库，请先安装：pip install requests")
    sys.exit(1)


# ============================================================
# 配置
# ============================================================

# 项目根目录（兼容脚本直接运行或从项目根运行）
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# 下载地址（GitHub 代理镜像）
DOWNLOAD_URLS = [
    "https://gh-proxy.com/https://github.com/mamonraab/NEU-DET/archive/refs/heads/main.zip",
    "https://mirror.ghproxy.com/https://github.com/mamonraab/NEU-DET/archive/refs/heads/main.zip",
    "https://ghproxy.net/https://github.com/mamonraab/NEU-DET/archive/refs/heads/main.zip",
]

# 本地路径
ZIP_DIR = PROJECT_ROOT / "01_data" / "downloads"
RAW_DIR = PROJECT_ROOT / "01_data" / "raw"
EXTRACT_DIR = RAW_DIR / "NEU-DET"
ZIP_PATH = ZIP_DIR / "NEU-DET-main.zip"

# NEU-DET 6类缺陷
DEFECT_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


# ============================================================
# 下载功能
# ============================================================

def download_file(url: str, save_path: Path, chunk_size: int = 8192) -> bool:
    """
    下载文件，支持断点续传。
    
    Args:
        url: 下载链接
        save_path: 保存路径
        chunk_size: 分块大小
    
    Returns:
        bool: 下载是否成功
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 检查是否已有完整下载（通过临时标记文件判断）
    done_marker = save_path.with_suffix(save_path.suffix + ".done")
    if save_path.exists() and done_marker.exists():
        print(f"[SKIP] 文件已下载完成：{save_path}")
        print(f"       文件大小：{save_path.stat().st_size / 1024 / 1024:.1f} MB")
        return True

    # 断点续传：获取已下载字节数
    resume_byte = 0
    if save_path.exists():
        resume_byte = save_path.stat().st_size
        print(f"[INFO] 检测到部分下载，从 {resume_byte / 1024 / 1024:.1f} MB 处续传...")

    headers = {}
    if resume_byte > 0:
        headers["Range"] = f"bytes={resume_byte}-"

    print(f"[INFO] 正在下载：{url}")
    print(f"[INFO] 保存到：{save_path}")

    try:
        response = requests.get(url, headers=headers, stream=True, timeout=60)
        
        # 检查响应状态
        if response.status_code == 416:
            # Range 不满足，文件可能已完整
            print("[INFO] 文件似乎已完整下载。")
            done_marker.touch()
            return True
        
        response.raise_for_status()

        # 确定总大小
        total_size = int(response.headers.get("content-length", 0))
        if response.status_code == 206 and total_size > 0:
            # Partial Content，total_size 是剩余部分
            content_range = response.headers.get("content-range", "")
            if "/" in content_range:
                total_size = int(content_range.split("/")[1])
        total_size_str = f"{total_size / 1024 / 1024:.1f} MB" if total_size else "未知"

        print(f"[INFO] 文件总大小：{total_size_str}")
        print("-" * 60)

        # 开始下载
        mode = "ab" if resume_byte > 0 and response.status_code == 206 else "wb"
        downloaded = resume_byte if mode == "ab" else 0
        start_time = time.time()
        last_print_time = start_time

        with open(save_path, mode) as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    # 每 2 秒打印一次进度
                    now = time.time()
                    if now - last_print_time >= 2.0 or total_size == 0:
                        if total_size > 0:
                            pct = downloaded / total_size * 100
                            elapsed = now - start_time
                            speed = (downloaded - resume_byte) / max(elapsed, 0.01) / 1024 / 1024
                            print(
                                f"  进度：{downloaded / 1024 / 1024:.1f} / "
                                f"{total_size / 1024 / 1024:.1f} MB "
                                f"({pct:.1f}%)  速度：{speed:.2f} MB/s",
                                end="\r"
                            )
                        last_print_time = now

        elapsed = time.time() - start_time
        print()
        print("-" * 60)
        print(f"[OK] 下载完成！文件大小：{downloaded / 1024 / 1024:.1f} MB，"
              f"耗时：{elapsed:.1f}s")

        # 写入完成标记
        done_marker.touch()
        return True

    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] 下载失败：{e}")
        return False


def try_download(urls: list, save_path: Path) -> bool:
    """
    依次尝试多个下载地址。
    """
    # 首先检查是否已完成
    done_marker = save_path.with_suffix(save_path.suffix + ".done")
    if save_path.exists() and done_marker.exists():
        print(f"[SKIP] 文件已下载完成：{save_path}")
        print(f"       文件大小：{save_path.stat().st_size / 1024 / 1024:.1f} MB")
        return True

    for i, url in enumerate(urls):
        print(f"\n{'=' * 60}")
        print(f"[INFO] 尝试下载源 {i + 1}/{len(urls)}")
        print(f"{'=' * 60}")
        if download_file(url, save_path):
            return True
        else:
            print(f"[WARN] 下载源 {i + 1} 失败，尝试下一个...")
            # 清理部分下载文件以便下一个源重新下载
            if save_path.exists() and not done_marker.exists():
                save_path.unlink()

    print("[ERROR] 所有下载源均失败！")
    return False


# ============================================================
# 解压功能
# ============================================================

def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """
    解压 ZIP 文件。如果已解压则跳过。
    
    NEU-DET 的 ZIP 内部结构：
      NEU-DET-main/
        IMAGES/   -- .jpg 图片
        ANNOTATIONS/ -- .xml 标注
        ...
    
    解压后会将内容移到 extract_to 目录下。
    """
    done_marker = extract_to / ".extracted"
    
    if extract_to.exists() and done_marker.exists():
        print(f"\n[SKIP] 数据集已解压：{extract_to}")
        return True

    if not zip_path.exists():
        print(f"[ERROR] ZIP 文件不存在：{zip_path}")
        return False

    print(f"\n[INFO] 正在解压：{zip_path}")
    print(f"[INFO] 解压到：{extract_to}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # 列出压缩包内的顶层目录
            namelist = zf.namelist()
            top_dirs = set()
            for name in namelist:
                parts = name.split("/")
                if len(parts) > 1:
                    top_dirs.add(parts[0])
            
            print(f"[INFO] 压缩包顶层目录：{top_dirs}")
            print(f"[INFO] 压缩包内文件数：{len(namelist)}")
            
            total = len(namelist)
            # 先解压到临时目录
            tmp_extract = extract_to.parent / "_NEU-DET_tmp"
            if tmp_extract.exists():
                import shutil
                shutil.rmtree(tmp_extract)

            for i, member in enumerate(zf.namelist()):
                if i % 200 == 0:
                    print(f"  解压进度：{i}/{total} ...", end="\r")
                zf.extract(member, tmp_extract)
            
            print(f"  解压进度：{total}/{total} ... done")
            
            # 找到解压后的实际目录（可能是 NEU-DET-main/）
            extracted_items = list(tmp_extract.iterdir())
            if len(extracted_items) == 1 and extracted_items[0].is_dir():
                # 单个顶层目录，将其内容移到 extract_to
                src_dir = extracted_items[0]
                print(f"[INFO] 检测到内部目录：{src_dir.name}，将内容移至目标路径")
                
                if extract_to.exists():
                    import shutil
                    shutil.rmtree(extract_to)
                
                import shutil
                shutil.move(str(src_dir), str(extract_to))
                shutil.rmtree(tmp_extract)
            else:
                # 多个项，直接重命名
                import shutil
                if extract_to.exists():
                    shutil.rmtree(extract_to)
                shutil.move(str(tmp_extract), str(extract_to))

        # 写入完成标记
        done_marker.touch()
        print(f"[OK] 解压完成！")
        return True

    except zipfile.BadZipFile:
        print(f"[ERROR] ZIP 文件损坏：{zip_path}")
        print(f"[INFO] 请删除后重新下载：del \"{zip_path}\"")
        return False
    except Exception as e:
        print(f"[ERROR] 解压失败：{e}")
        return False


# ============================================================
# 统计功能
# ============================================================

def print_dataset_stats(data_dir: Path):
    """
    打印 NEU-DET 数据集统计信息。
    """
    print("\n" + "=" * 60)
    print("  NEU-DET 数据集统计信息")
    print("=" * 60)

    if not data_dir.exists():
        print(f"[ERROR] 数据集目录不存在：{data_dir}")
        return

    # 查找图片目录
    images_dir = None
    annotations_dir = None

    for subdir in data_dir.rglob("*"):
        if subdir.is_dir():
            if subdir.name.upper() == "IMAGES":
                images_dir = subdir
            elif subdir.name.upper() == "ANNOTATIONS":
                annotations_dir = subdir

    # 也检查 data_dir 本身
    if images_dir is None:
        images_dir = data_dir / "IMAGES"
    if annotations_dir is None:
        annotations_dir = data_dir / "ANNOTATIONS"

    # --- 图片统计 ---
    print(f"\n[图片目录] {images_dir}")
    image_files = sorted(
        list(images_dir.glob("*.jpg")) +
        list(images_dir.glob("*.jpeg")) +
        list(images_dir.glob("*.png")) +
        list(images_dir.glob("*.bmp"))
    )
    print(f"  图片总数：{len(image_files)}")

    # 按类别统计
    class_counts = defaultdict(list)
    unknown_files = []

    for img_path in image_files:
        matched = False
        fname = img_path.stem.lower()
        for cls in DEFECT_CLASSES:
            if cls in fname:
                class_counts[cls].append(img_path.name)
                matched = True
                break
        if not matched:
            # NEU-DET 文件名格式：{class_name}_{number}.jpg
            # 例如：crazing_1.jpg, inclusion_10.jpg
            for cls in DEFECT_CLASSES:
                if fname.startswith(cls):
                    class_counts[cls].append(img_path.name)
                    matched = True
                    break
        if not matched:
            unknown_files.append(img_path.name)

    print(f"\n  各类别数量：")
    print(f"  {'类别':<20s} {'数量':>6s}   示例文件")
    print(f"  {'-'*20} {'-'*6}   {'-'*30}")
    
    total = 0
    for cls in DEFECT_CLASSES:
        count = len(class_counts.get(cls, []))
        total += count
        examples = class_counts.get(cls, [])[:3]
        examples_str = ", ".join(examples) if examples else "-"
        print(f"  {cls:<20s} {count:>6d}   {examples_str}")

    if unknown_files:
        print(f"\n  [WARN] 未匹配类别的文件（{len(unknown_files)}个）：")
        for f in unknown_files[:10]:
            print(f"         {f}")
        if len(unknown_files) > 10:
            print(f"         ... 及其他 {len(unknown_files) - 10} 个")

    print(f"\n  合计（按类别匹配）：{total}")
    print(f"  期望总数：1800（6类 x 300张）")

    # --- 标注统计 ---
    print(f"\n[标注目录] {annotations_dir}")
    if annotations_dir.exists():
        xml_files = sorted(annotations_dir.glob("*.xml"))
        print(f"  XML 标注文件数：{len(xml_files)}")
        
        # 解析几个 XML 文件展示格式
        if xml_files:
            sample_xml = xml_files[0]
            print(f"\n  标注格式示例（{sample_xml.name}）：")
            try:
                content = sample_xml.read_text(encoding="utf-8", errors="ignore")
                lines = content.strip().split("\n")
                for line in lines[:15]:
                    print(f"    {line}")
                if len(lines) > 15:
                    print(f"    ... （共 {len(lines)} 行）")
            except Exception:
                pass
    else:
        print(f"  [WARN] 标注目录不存在")

    # --- 目录结构 ---
    print(f"\n[目录结构]")
    print_tree(data_dir, prefix="  ", max_depth=2, max_items=8)

    print("\n" + "=" * 60)
    print("  数据集准备完毕！")
    print("=" * 60)


def print_tree(directory: Path, prefix: str = "", max_depth: int = 2, 
               max_items: int = 10, current_depth: int = 0):
    """打印目录树结构。"""
    if current_depth >= max_depth:
        return
    
    if not directory.exists():
        print(f"{prefix}[不存在] {directory}")
        return

    items = sorted(directory.iterdir(), key=lambda x: (not x.is_dir(), x.name))
    
    # 分离目录和文件
    dirs = [x for x in items if x.is_dir()]
    files = [x for x in items if x.is_file()]
    
    # 显示目录
    for i, d in enumerate(dirs):
        is_last_dir = (i == len(dirs) - 1) and len(files) == 0
        connector = "└── " if is_last_dir else "├── "
        print(f"{prefix}{connector}{d.name}/")
        
        # 递归显示子内容
        sub_files = sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name))
        sub_dirs = [x for x in sub_files if x.is_dir()]
        sub_regular = [x for x in sub_files if x.is_file()]
        
        child_prefix = prefix + ("    " if is_last_dir else "│   ")
        
        # 显示子目录
        for j, sd in enumerate(sub_dirs):
            is_last = (j == len(sub_dirs) - 1) and len(sub_regular) == 0
            c = "└── " if is_last else "├── "
            print(f"{child_prefix}{c}{sd.name}/")
        
        # 显示文件（限制数量）
        show_count = min(len(sub_regular), max_items)
        for k in range(show_count):
            is_last = (k == show_count - 1) and (len(sub_regular) <= max_items)
            c = "└── " if is_last else "├── "
            print(f"{child_prefix}{c}{sub_regular[k].name}")
        
        if len(sub_regular) > max_items:
            print(f"{child_prefix}    ... 及其他 {len(sub_regular) - max_items} 个文件")
    
    # 显示文件
    show_count = min(len(files), max_items)
    for i in range(show_count):
        is_last = (i == show_count - 1) and (len(files) <= max_items)
        connector = "└── " if is_last else "├── "
        print(f"{prefix}{connector}{files[i].name}")
    
    if len(files) > max_items:
        print(f"{prefix}    ... 及其他 {len(files) - max_items} 个文件")


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 60)
    print("  NEU-DET 钢材表面缺陷数据集 — 下载工具")
    print("  东北大学 | 1800张 | 6类缺陷 | Pascal VOC 格式")
    print("=" * 60)

    # Step 1: 下载
    print(f"\n[项目根目录] {PROJECT_ROOT}")
    print(f"[ZIP 保存路径] {ZIP_PATH}")
    print(f"[解压目标路径] {EXTRACT_DIR}")

    if not try_download(DOWNLOAD_URLS, ZIP_PATH):
        print("\n[FAILED] 下载失败，请检查网络连接后重试。")
        print("[TIP] 也可以手动下载 ZIP 文件并放到：")
        print(f"      {ZIP_PATH}")
        sys.exit(1)

    # Step 2: 解压
    if not extract_zip(ZIP_PATH, EXTRACT_DIR):
        print("\n[FAILED] 解压失败！")
        sys.exit(1)

    # Step 3: 统计
    print_dataset_stats(EXTRACT_DIR)

    # 完成
    print(f"\n下一步：运行 02_convert_yolo.py 转换为 YOLO 格式")


if __name__ == "__main__":
    main()
