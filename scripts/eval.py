# -*- coding: utf-8 -*-
"""
eval.py — 用指定权重在指定数据集上做验证，打印并保存指标。

用法：
  python scripts/eval.py --weights runs/full_yolo26n_512/weights/best.pt --data data/yolo/data_origval.yaml --name eval_full_on_origval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# PyCharm 兜底：工程根下有同名目录 ultralytics（不是包），把真包目录放到 sys.path 最前
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--project", default=str(ROOT / "runs"))
    args = ap.parse_args()

    import importlib

    YOLO = importlib.import_module("ultralytics").YOLO
    m = YOLO(args.weights)
    r = m.val(data=args.data, imgsz=args.imgsz, device=args.device,
              project=args.project, name=args.name, exist_ok=True, verbose=False)
    b = r.box
    out = {
        "weights": args.weights, "data": args.data,
        "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
        "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
    }
    print(json.dumps(out, ensure_ascii=False))
    save = Path(args.project) / args.name / "eval_summary.json"
    save.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
