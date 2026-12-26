# -*- coding: utf-8 -*-
"""
add_smoking_dataset.py —— 把 E:\\作业\\dataset\\smokeDateset 并入项目数据集 data/yolo/

源数据（Roboflow 导出，YOLO 检测格式，Apache-2.0）：
  train/images 6030 张 / valid 1729 张 / test 862 张，1 个类别：0 = smoking
  （框画的是「手里/嘴里的香烟」，不是地上的烟头 cig_butt）
  标签为 5 列：cls cx cy w h，全部 class 0。
  源里有 45 个没有对应图片的孤立标签（train 36 / valid 4 / test 5）→ 跳过。
  另有 2 个空标签文件（valid 1 / test 1）→ 当背景图保留。

并入规则：
  * 目录：valid → val（项目统一用 val 命名）；train / test 不变
  * 图片：硬链接到 data/yolo/images/<split>/，文件名保持不变（Roboflow 名，已验证与现有 2070 个文件零重名）
  * 类别：smoking 0 → 1（项目约定 0 = cig_butt，1 = smoking）
  * 标签：重写到 data/yolo/labels/<split>/<stem>.txt，5 列格式不变
  * 重写 data.yaml：names 加 1: smoking，并加 test: images/test

可重复运行（已存在的图片/标签会跳过或覆盖标签，不会重复计数）。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(r"E:\作业\dataset\smokeDateset")
DST = ROOT / "data" / "yolo"

SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}
SMOKING_CLS = 1  # 0 = cig_butt（原有），1 = smoking（本次并入）


def place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    if not SRC.is_dir():
        raise SystemExit(f"源目录不存在: {SRC}")

    total_img = 0
    total_lbl = 0
    total_orphan = 0
    bad_lines = 0

    for src_split, dst_split in SPLIT_MAP.items():
        simg = SRC / src_split / "images"
        slbl = SRC / src_split / "labels"
        dimg = DST / "images" / dst_split
        dlbl = DST / "labels" / dst_split
        dimg.mkdir(parents=True, exist_ok=True)
        dlbl.mkdir(parents=True, exist_ok=True)

        imgs = sorted(p for p in simg.glob("*.jpg"))
        img_stems = {p.stem for p in imgs}
        lbl_files = list(slbl.glob("*.txt"))
        orphans = [p for p in lbl_files if p.stem not in img_stems]

        n_img = n_box = n_empty = 0
        for p in imgs:
            stem = p.stem
            place(p, dimg / (stem + ".jpg"))
            lf = slbl / (stem + ".txt")
            lines = []
            if lf.exists():
                for ln in lf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    t = ln.split()
                    if len(t) < 5:
                        continue
                    try:
                        vals = [float(x) for x in t[1:5]]
                    except ValueError:
                        bad_lines += 1
                        continue
                    if not all(0.0 <= v <= 1.0 for v in vals):
                        bad_lines += 1
                        continue
                    lines.append(f"{SMOKING_CLS} {vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f}")
                    n_box += 1
            if not lines:
                n_empty += 1
            (dlbl / (stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            n_img += 1

        total_img += n_img
        total_lbl += n_box
        total_orphan += len(orphans)
        print(f"[{src_split:5s} -> {dst_split:5s}] 图片 {n_img}  框 {n_box}  空标签(背景) {n_empty}  "
              f"跳过孤立标签 {len(orphans)}")

    # 重写 data.yaml：2 类 + test
    data_yaml = DST / "data.yaml"
    data_yaml.write_text(
        "# 烟头检测数据集（0 = cig_butt 地上烟头；1 = smoking 手里/嘴里的香烟）\n"
        "# 由 scripts/convert_coco_to_yolo.py + scripts/add_smoking_dataset.py 生成\n"
        f"path: {DST.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: cig_butt\n"
        "  1: smoking\n",
        encoding="utf-8",
    )

    print(f"\n本次并入：图片 {total_img} 张、框 {total_lbl} 个、跳过孤立标签 {total_orphan} 个、坏行 {bad_lines} 行")
    print("已重写:", data_yaml)


if __name__ == "__main__":
    main()
