# -*- coding: utf-8 -*-
"""
predict_smoking_test.py —— 在 smoking 的 test 分片（data/yolo/images/test，862 张，带标签）上跑批量预测，
结果存 outputs\\pred_smoking_test\\。

说明：
  * real_test 是原来「烟头数据集」的 10 张无标注目检图（全是地上的烟头）→ 用 predict_real_test.py；
  * 新并入的 smoking 数据带的 test 分片（862 张，手里/嘴里的香烟）在这里 → 用本脚本看它的检出效果。

在 PyCharm 里右键 → Run 即可。想快速先看几张，把 MAX_IMAGES 改成 20。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

# 同 predict_real_test.py：防止 PyCharm 的工程根让 `import ultralytics` 变成命名空间包
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

# ============================ 配置区（按需修改）============================
WEIGHTS = str(ROOT / "runs" / "baseline_yolo26n_512" / "weights" / "best.pt")
SOURCE = str(ROOT / "data" / "yolo" / "images" / "test")
OUT = str(ROOT / "outputs" / "pred_smoking_test")
CONF = 0.35
IOU = 0.5
IMGSZ = 640
DEVICE = "0"          # "0" = GPU；"cpu" = CPU
MAX_IMAGES =5        # 0 = 全部 862 张；想先看几张就改 20
# =========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    w = Path(WEIGHTS)
    if not w.exists():
        print(f"找不到权重: {w}")
        print("请先右键 Run train_baseline.py 训练出 best.pt，或改上面的 WEIGHTS。")
        return

    import importlib
    from collections import Counter

    YOLO = importlib.import_module("ultralytics").YOLO
    model = YOLO(str(w))
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(SOURCE).iterdir() if p.suffix.lower() in IMG_EXT)
    if MAX_IMAGES:
        files = files[:MAX_IMAGES]

    print(f"待预测 {len(files)} 张  source={SOURCE}")

    cls_cnt = Counter()
    total = 0
    for i, p in enumerate(files, 1):
        r = model.predict(str(p), conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
        total += len(r.boxes)
        for c in r.boxes.cls.tolist():
            cls_cnt[model.names[int(c)]] += 1
        cv2.imwrite(str(out / f"{p.stem}_pred.jpg"), r.plot())
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)} ...")

    print(f"共 {len(files)} 张，检出 {total} 个框 -> {out}")
    print("按类别:", dict(cls_cnt))


if __name__ == "__main__":
    main()
