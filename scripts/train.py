# -*- coding: utf-8 -*-
"""
train.py — 用 Ultralytics YOLO26 训练烟头检测模型。

推荐用法（不用终端）：
    PyCharm 里直接右键 Run 项目根目录的 `train_baseline.py`（配置都在那个文件顶部）

也支持命令行：
    python scripts/train.py --data data/yolo/data_orig.yaml --name baseline_yolo26n_512 --epochs 30

本文件里的 run_train() 封装了：
    model.train(...) → 用 best.pt 再验证一次 → 写 runs/<name>/train_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# PyCharm 兜底：工程根里有同名目录 ultralytics（不是包），要保证 import 到真正的包
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

DEFAULT_MODEL = r"E:\JetBrains\yolo\ultralytics\yolo26n.pt"
DEFAULT_DATA = str(ROOT / "data" / "yolo" / "data_orig.yaml")


def run_train(model: str = DEFAULT_MODEL, data: str = DEFAULT_DATA, epochs: int = 30,
              imgsz: int = 512, batch: int = 16, device: str = "0", workers: int = 4,
              seed: int = 0, name: str = "baseline_yolo26n_512",
              project: str = str(ROOT / "runs"), patience: int = 0, cache: bool = False,
              exist_ok: bool = True, pretrained: bool = True) -> dict:
    import importlib

    YOLO = importlib.import_module("ultralytics").YOLO  # PyCharm 索引不到 editable 安装的 ultralytics，动态导入避免标红

    print(f"[train] model={model}")
    print(f"[train] data={data}  epochs={epochs}  imgsz={imgsz}  batch={batch}  device={device}")
    t0 = time.time()
    m = YOLO(model)
    m.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        seed=seed,
        project=project,
        name=name,
        patience=patience,
        cache=cache,
        exist_ok=exist_ok,
        pretrained=pretrained,
        plots=True,
        verbose=True,
    )
    train_sec = time.time() - t0
    save_dir = Path(getattr(m.trainer, "save_dir", Path(project) / name))
    best = save_dir / "weights" / "best.pt"
    print(f"[train] 训练结束，用时 {train_sec/60:.1f} min；best={best}")

    summary = {"name": name, "data": data, "model": model, "epochs": epochs,
               "imgsz": imgsz, "batch": batch, "train_seconds": round(train_sec, 1),
               "best": str(best)}

    # 训练完顺手用 best.pt 再验证一次，把指标写进 summary
    if best.exists():
        mv = YOLO(str(best))
        val = mv.val(data=data, imgsz=imgsz, device=device, workers=workers,
                     project=project, name=f"{name}_val", exist_ok=True, verbose=False)
        b = val.box
        summary.update({
            "mAP50": round(float(b.map50), 4),
            "mAP50-95": round(float(b.map), 4),
            "precision": round(float(b.mp), 4),
            "recall": round(float(b.mr), 4),
        })
        print("[val]", json.dumps({k: summary[k] for k in ("mAP50", "mAP50-95", "precision", "recall")},
                                  ensure_ascii=False))

    (save_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train] summary -> {save_dir / 'train_summary.json'}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="baseline_yolo26n_512")
    ap.add_argument("--project", default=str(ROOT / "runs"))
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--exist-ok", action="store_true", default=True)
    args = ap.parse_args()

    run_train(model=args.model, data=args.data, epochs=args.epochs, imgsz=args.imgsz,
              batch=args.batch, device=args.device, workers=args.workers, seed=args.seed,
              name=args.name, project=args.project, patience=args.patience,
              cache=args.cache, exist_ok=args.exist_ok)


if __name__ == "__main__":
    main()
