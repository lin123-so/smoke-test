# -*- coding: utf-8 -*-
"""
preview_labels.py — 把 YOLO 标签框画到图上，用来肉眼检查「转换/合成」后的框是否对齐。

用法：
  python scripts/preview_labels.py --split train --pattern "syn_*.jpg" --limit 12 --out outputs/preview
  python scripts/preview_labels.py --split val --limit 8 --out outputs/preview
  python scripts/preview_labels.py --split real_test --out outputs/preview   # 无标签，只复印
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo"


def draw(img, lbl: Path, color=(0, 255, 0)):
    if not lbl.exists():
        return 0
    h, w = img.shape[:2]
    n = 0
    for line in lbl.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        cx, cy, nw, nh = map(float, t[1:5])
        x1, y1 = int((cx - nw / 2) * w), int((cy - nh / 2) * h)
        x2, y2 = int((cx + nw / 2) * w), int((cy + nh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{t[0]} {(nw*w):.0f}x{(nh*h):.0f}px", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--pattern", default="*.jpg")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "preview"))
    ap.add_argument("--save-json", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = DATA / "images" / args.split
    lbl_dir = DATA / "labels" / args.split
    files = sorted(img_dir.glob(args.pattern))[: args.limit]
    total = 0
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        n = draw(img, lbl_dir / (p.stem + ".txt"))
        total += n
        cv2.imwrite(str(out / f"{args.split}_{p.name}"), img)
    print(f"已画 {len(files)} 张，框 {total} 个 -> {out}")


if __name__ == "__main__":
    main()
