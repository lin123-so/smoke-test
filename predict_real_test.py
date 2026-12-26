# -*- coding: utf-8 -*-
"""
predict_real_test.py —— 用训练好的权重对 real_test 的 10 张图批量预测，结果存 outputs\\pred_real_test\\

在 PyCharm 里直接右键 → Run 即可（先跑完 train_baseline.py）。
real_test 没有标注，只能人眼检查检出效果，不能算 mAP。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

# 同 train_baseline.py：防止 PyCharm 的工程根让 `import ultralytics` 变成命名空间包
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

# ============================ 配置区（按需修改）============================
WEIGHTS = str(ROOT / "runs" / "baseline_yolo26n_512" / "weights" / "best.pt")
SOURCE = str(ROOT / "data" / "yolo" / "images" / "real_test")
OUT = str(ROOT / "outputs" / "pred_real_test")
CONF = 0.35
IOU = 0.5
IMGSZ = 640
DEVICE = "0"          # "0" = GPU；"cpu" = CPU
# =========================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    w = Path(WEIGHTS)
    if not w.exists():
        print(f"找不到权重: {w}")
        print("请先右键 Run train_baseline.py 训练出 best.pt，或改上面的 WEIGHTS。")
        return

    import importlib

    YOLO = importlib.import_module("ultralytics").YOLO  # PyCharm 下标红的问题见 train_baseline.py 注释
    model = YOLO(str(w))
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(SOURCE).iterdir() if p.suffix.lower() in IMG_EXT)

    print(f"{'file':<22}{'n':>3}  confs")
    total = 0
    for p in files:
        r = model.predict(str(p), conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
        confs = ", ".join(f"{float(c):.2f}" for c in r.boxes.conf.tolist())
        total += len(r.boxes)
        print(f"{p.name:<22}{len(r.boxes):>3}  {confs}")
        cv2.imwrite(str(out / f"{p.stem}_pred.jpg"), r.plot())  # r.plot() 返回带框 BGR 图
    print(f"共 {len(files)} 张，检出 {total} 个框 -> {out}")


if __name__ == "__main__":
    main()
