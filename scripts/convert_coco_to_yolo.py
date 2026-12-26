# -*- coding: utf-8 -*-
"""
convert_coco_to_yolo.py  —  烟头检测数据集：COCO JSON → Ultralytics YOLO 检测格式

为什么需要转：
  Ultralytics YOLO 系列训练只认「每张图一个 .txt」的 YOLO 标签格式；
  原始 zip 里是 COCO 格式（train/coco_annotations.json、val/coco_annotations.json）。
  这个脚本做一次性转换，不丢任何检测框信息。

转换规则：
  COCO bbox = [x_min, y_min, w, h]（像素，左上角）
  YOLO 行   = "cls cx cy w h"（归一化到 0~1，中心点坐标）
  category_id 1 (cig_butt) → class 0

用法（YOLO conda 环境里）：
  python scripts/convert_coco_to_yolo.py

输出（默认 E:/JetBrains/yolo/cigarette_alarm/data/yolo）：
  images/train_orig/  labels/train_orig/   # 原始 2000 张（基线训练用）
  images/val_orig/    labels/val_orig/     # 原始 200 张
  images/train/       labels/train/        # 工作集（之后由 add_smoking_dataset.py 并入 smoking 数据）
  images/val/         labels/val/
  images/real_test/                        # 10 张无标注，只做 predict / 人工目检
  data_orig.yaml                           # 原始 train_orig + val_orig（基线）
  data.yaml                                # train + val（之后 add_smoking_dataset.py 会重写成 2 类）

注意：本脚本重跑会把 data.yaml 写回单类版本；若已并入 smoking，重跑后要再跑一次
      scripts/add_smoking_dataset.py 才能恢复 2 类 data.yaml。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = r"E:\cv\05-拓展\项目实战\参考数据集\烟头检测数据集.zip"
DEFAULT_OUT = ROOT / "data" / "yolo"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fix_zip_name(name: str) -> str:
    """zip 里中文目录名是 UTF-8 字节但没有打 UTF-8 标志位，Python 会按 cp437 解码成乱码，这里还原。"""
    try:
        return name.encode("cp437").decode("utf-8")
    except Exception:
        return name


def place(src: Path, dst: Path) -> None:
    """用硬链接复制（同盘不占额外空间），失败则退回复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_zip_entry(zf: zipfile.ZipFile, suffix: str) -> bytes:
    for zi in zf.infolist():
        if fix_zip_name(zi.filename).endswith(suffix):
            return zf.read(zi)
    raise FileNotFoundError(suffix)


def convert_split(zf: zipfile.ZipFile, split: str, out: Path) -> dict:
    """把 split(coco json) 转成 YOLO txt，写到 out/labels/<split>_orig。"""
    raw = read_zip_entry(zf, f"{split}/coco_annotations.json")
    d = json.loads(raw.decode("utf-8"))

    # 类别映射：按 category_id 排序，映射到 0..n-1
    cats = sorted(d["categories"], key=lambda c: c["id"])
    cat2yolo = {c["id"]: i for i, c in enumerate(cats)}
    names = {i: c["name"] for i, c in enumerate(cats)}

    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    lbl_dir = out / "labels" / f"{split}_orig"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    n_imgs = 0
    n_boxes = 0
    n_empty = 0
    box_sizes = []
    for im in d["images"]:
        W, H = float(im["width"]), float(im["height"])
        stem = Path(im["file_name"]).stem
        lines = []
        for a in anns_by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            cx = (x + w / 2.0) / W
            cy = (y + h / 2.0) / H
            nw = w / W
            nh = h / H
            cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
            nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
            lines.append(f"{cat2yolo[a['category_id']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            n_boxes += 1
            box_sizes.append((w, h))
        if not lines:
            n_empty += 1
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_imgs += 1

    return dict(split=split, images=n_imgs, boxes=n_boxes, empty=n_empty, names=names,
                min_side=min(min(b) for b in box_sizes) if box_sizes else 0,
                max_side=max(max(b) for b in box_sizes) if box_sizes else 0)


def yaml_text(path: str, train: str, val: str, names: dict) -> str:
    lines = [
        "# 烟头检测（cig_butt）数据集配置 —— 由 scripts/convert_coco_to_yolo.py 生成",
        f"path: {path}",
        f"train: {train}",
        f"val: {val}",
        "names:",
    ]
    for i, n in names.items():
        lines.append(f"  {i}: {n}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="烟头数据集 COCO -> YOLO 转换")
    ap.add_argument("--zip", default=DEFAULT_ZIP, help="原始 zip 路径")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录（data/yolo）")
    args = ap.parse_args()

    out = Path(args.out)
    img_root = out / "images"
    for d in ["train_orig", "val_orig", "train", "val", "real_test"]:
        (img_root / d).mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip) as zf:
        # 1) 解压图片
        n_img = {"train": 0, "val": 0, "real_test": 0}
        for zi in zf.infolist():
            if zi.is_dir():
                continue
            name = fix_zip_name(zi.filename)
            low = name.lower()
            ext = Path(name).suffix.lower()
            if ext not in IMG_EXT:
                continue
            if "/train/images/" in low:
                split, sub = "train", "train_orig"
            elif "/val/images/" in low:
                split, sub = "val", "val_orig"
            elif "/real_test/" in low:
                split, sub = "real_test", "real_test"
            else:
                continue
            dst = img_root / sub / Path(name).name
            with zf.open(zi) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            n_img[split] += 1

        # 2) 转换标签
        stats = {
            "train": convert_split(zf, "train", out),
            "val": convert_split(zf, "val", out),
        }

    # 3) 工作集 train / val = 原始文件的硬链接（augment 脚本再往里面加合成样本）
    for split in ("train", "val"):
        src_dir = img_root / f"{split}_orig"
        dst_dir = img_root / split
        for p in sorted(src_dir.iterdir()):
            place(p, dst_dir / p.name)
        src_lbl = out / "labels" / f"{split}_orig"
        dst_lbl = out / "labels" / split
        for p in sorted(src_lbl.iterdir()):
            place(p, dst_lbl / p.name)

    names = stats["train"]["names"]
    posix = out.as_posix()
    (out / "data_orig.yaml").write_text(
        yaml_text(posix, "images/train_orig", "images/val_orig", names), encoding="utf-8")
    (out / "data.yaml").write_text(
        yaml_text(posix, "images/train", "images/val", names), encoding="utf-8")

    print("== COCO -> YOLO 转换完成 ==")
    print(f"输出目录: {out}")
    for s in ("train", "val"):
        st = stats[s]
        print(f"[{s:5s}] 图片={st['images']}  框={st['boxes']}  空标签={st['empty']}  "
              f"框边长(px) min={st['min_side']} max={st['max_side']}")
    print(f"[real_test] 图片={n_img['real_test']}（无标注，只做 predict）")
    print("类别:", names)
    print("已生成: data_orig.yaml / data.yaml")


if __name__ == "__main__":
    main()
