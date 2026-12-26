# -*- coding: utf-8 -*-
"""
make_demo_video.py — 把一张图做成几秒钟的“模拟摄像头视频”（轻微抖动/漂移），
用于在没有接摄像头时验证整条链路：采集 → YOLO 检测 → 跟踪 → 去抖 → 弹窗报警。

用法：
  python scripts/make_demo_video.py --image data/yolo/images/real_test/0004.JPG ^
      --out outputs/demo/demo.mp4 --seconds 6 --fps 10
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "data" / "yolo" / "images" / "real_test" / "0004.JPG"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo" / "demo.mp4"))
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)
    img = cv2.resize(img, (512, 512))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = int(args.seconds * args.fps)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (512, 512))
    if not writer.isOpened():
        raise RuntimeError("VideoWriter 打不开，mp4v 编码不可用")

    h, w = img.shape[:2]
    for i in range(n):
        # 轻微平移 + 轻微缩放，模拟固定摄像头的微小抖动（保持跟踪 ID 稳定）
        dx = 3.0 * math.sin(i / 12.0)
        dy = 2.0 * math.cos(i / 17.0)
        scale = 1.0 + 0.015 * math.sin(i / 20.0)
        M = np.array([[scale, 0, (1 - scale) * w / 2 + dx],
                      [0, scale, (1 - scale) * h / 2 + dy]], dtype=np.float32)
        frame = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        writer.write(frame)
    writer.release()
    print(f"demo 视频: {out}  ({n} 帧, {args.fps} fps, {args.seconds}s) 源图: {args.image}")


if __name__ == "__main__":
    main()
