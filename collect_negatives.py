# -*- coding: utf-8 -*-
"""
collect_negatives.py —— 用摄像头采集「负样本」（画面里没有烟头时的场景帧）

用途：摄像头把天花板灯、衣服、桌面误当烟头 → 把「没有烟头的真实场景」当背景图喂给模型
      （YOLO 的空标签 txt = 背景图 / 负样本），重训后这类误报会被压下去。

用法（PyCharm 里直接右键 Run）：
    1. 摄像头对着要监控的场景，画面里不要出现烟头（也别拿烟头/手机里的烟头图对着镜头）
    2. 右键 Run 本文件，每隔 INTERVAL 秒自动存一帧，按 q 或达到 MAX_FRAMES 自动退出
    3. 存到 data/yolo/images/train/neg_cam_*.jpg + data/yolo/labels/train/neg_cam_*.txt（空文件）
    4. 然后重新 Run train_baseline.py 训练（它现在用的是 data.yaml，train 目录会包含这些负样本）

注意：负样本只进 train，不进 val（别污染验证集）。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

# ============================ 配置区（按需修改）============================
SOURCE = 0                      # 0 = 本机摄像头（也可填 rtsp://...）
INTERVAL = 1.0                  # 每隔多少秒存一帧
MAX_FRAMES = 120                 # 最多存多少帧（60 帧 ≈ 60 秒）
OUT_IMG = ROOT / "data" / "yolo" / "images" / "train"
OUT_LBL = ROOT / "data" / "yolo" / "labels" / "train"
# =========================================================================


def main():
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_LBL.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print(f"打不开摄像头: {SOURCE}")
        return
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    stamp = time.strftime("%Y%m%d_%H%M%S")
    saved = 0
    last = 0.0
    print("开始采集负样本：画面里请不要有烟头；按 q 退出。")
    while saved < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            print("读帧失败，退出。")
            break
        h, w = frame.shape[:2]
        cv2.putText(frame, f"NEG {saved}/{MAX_FRAMES}  (q to quit)", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("collect_negatives", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        now = time.time()
        if now - last >= INTERVAL:
            last = now
            name = f"neg_cam_{stamp}_{saved:03d}"
            cv2.imwrite(str(OUT_IMG / (name + ".jpg")), frame[:, :, :], [cv2.IMWRITE_JPEG_QUALITY, 92])
            (OUT_LBL / (name + ".txt")).write_text("", encoding="utf-8")  # 空标签 = 背景/负样本
            saved += 1
            print(f"  已存 {name}.jpg")
    cap.release()
    cv2.destroyAllWindows()
    print(f"完成：共存 {saved} 帧负样本 -> {OUT_IMG}")


if __name__ == "__main__":
    main()
