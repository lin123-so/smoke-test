# -*- coding: utf-8 -*-
"""
batch_predict.py — 用训练好的权重对图片文件夹批量预测，保存带框结果图 + 打印每张检出数量。

用法：
  python scripts/batch_predict.py --weights runs/baseline_yolo26n_512/weights/best.pt ^
      --source data/yolo/images/real_test --out outputs/pred_real_test --conf 0.35 --imgsz 640
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

# PyCharm 兜底：工程根下有同名目录 ultralytics（不是包），把真包目录放到 sys.path 最前
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "baseline_yolo26n_512" / "weights" / "best.pt"))
    ap.add_argument("--source", default=str(ROOT / "data" / "yolo" / "images" / "real_test"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "pred_real_test"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import importlib

    YOLO = importlib.import_module("ultralytics").YOLO
    model = YOLO(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.source).iterdir() if p.suffix.lower() in IMG_EXT)
    total = 0
    t0 = time.time()
    print(f"{'file':<22}{'n':>3}  confs")
    for p in files:
        r = model.predict(str(p), conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                          device=args.device, verbose=False)[0]
        n = len(r.boxes)
        total += n
        confs = ", ".join(f"{float(c):.2f}" for c in r.boxes.conf.tolist())
        print(f"{p.name:<22}{n:>3}  {confs}")
        vis = r.plot()  # BGR ndarray
        cv2.imwrite(str(out / f"{p.stem}_pred.jpg"), vis)
    print(f"共 {len(files)} 张，检出 {total} 个框，用时 {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
