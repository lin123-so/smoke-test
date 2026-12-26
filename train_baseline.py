# -*- coding: utf-8 -*-
"""
train_baseline.py —— 一键训练（在 PyCharm 里直接右键 → Run 即可，不需要终端）

使用前确认：
  * PyCharm 右下角/设置里的解释器选的是 conda 环境 YOLO
    （C:\\Users\\ASUS\\.conda\\envs\\YOLO\\python.exe）

要改训练设置：只改下面「配置区」，然后重新 Run。

训练结果：
  runs\\<NAME>\\weights\\best.pt
  runs\\<NAME>\\train_summary.json   （含 mAP50 / mAP50-95 / precision / recall）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# PyCharm 兜底：工程根 E:\JetBrains\yolo 下有同名目录 ultralytics（它不是 Python 包），
# 会让 `import ultralytics` 变成命名空间包。把真包所在目录放到 sys.path 最前面。
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

# ============================ 配置区（按需修改）============================
MODEL = r"E:\JetBrains\yolo\ultralytics\yolo26n.pt"     # 预训练权重（想换大模型可改 yolo26s.pt）
DATA = str(ROOT / "data" / "yolo" / "data.yaml")        # 数据集配置（train: images/train —— 负样本也加在这里；val: images/val）
NAME = "baseline_yolo26n_512"   # 实验名 → 输出在 runs\<NAME>（重训会覆盖同名旧权重；想保留旧的可改这个名字）
EPOCHS = 60                     # 训练轮数（约 12~15 分钟）
IMGSZ = 512                     # 输入尺寸（原图 512；想试小目标可改 640/960，更慢、更吃显存）
BATCH = 16                      # RTX 3050 4G 上 16 够用
DEVICE = "0"                    # "0" = 用 GPU；"cpu" = 用 CPU
WORKERS = 4
SEED = 0
# =========================================================================


def main():
    import importlib

    # 用 importlib 动态导入：PyCharm 的索引识别不了 editable 安装的 ultralytics，
    # 写 `from ultralytics import YOLO` 会被标红（实际能跑）。动态导入就不标红。
    YOLO = importlib.import_module("ultralytics").YOLO

    print(f"[train] model={MODEL}")
    print(f"[train] data={DATA}  epochs={EPOCHS}  imgsz={IMGSZ}  batch={BATCH}  device={DEVICE}")
    t0 = time.time()
    m = YOLO(MODEL)
    m.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,
        project=str(ROOT / "runs"),
        name=NAME,
        exist_ok=True,
        pretrained=True,
        plots=True,
        verbose=True,
    )
    train_sec = time.time() - t0
    save_dir = Path(getattr(m.trainer, "save_dir", ROOT / "runs" / NAME))
    best = save_dir / "weights" / "best.pt"
    print(f"[train] 训练结束，用时 {train_sec/60:.1f} min；best={best}")

    summary = {"name": NAME, "data": DATA, "model": MODEL, "epochs": EPOCHS,
               "imgsz": IMGSZ, "batch": BATCH, "train_seconds": round(train_sec, 1),
               "best": str(best)}

    # 训练完顺手用 best.pt 再验证一次，把指标写进 summary
    if best.exists():
        mv = YOLO(str(best))
        val = mv.val(data=DATA, imgsz=IMGSZ, device=DEVICE, workers=WORKERS,
                     project=str(ROOT / "runs"), name=f"{NAME}_val", exist_ok=True, verbose=False)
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


if __name__ == "__main__":
    main()
