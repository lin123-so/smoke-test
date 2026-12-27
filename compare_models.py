# -*- coding: utf-8 -*-
"""
compare_models.py — 模型对比实验一键脚本（PyCharm 右键 Run 即可，不需要终端）

这一版按「稳」调过参（RTX 3050 Laptop 4G 显存）：
  BATCH = 8（省一半显存）、WORKERS = 2、每个模型跑完歇 20 秒、清理显存缓存。
  时间会久一点（预计 4–6 小时），但基本不会把电脑跑崩。

做什么：
  用同一份数据、同一组超参，依次训练 YOLO26n / YOLO11n / YOLOv8n / YOLO26s，
  每个跑完写 runs/<NAME>/train_summary.json，最后汇总打印对比表并写 runs/compare_summary.json。

断点续跑：
  已经跑完的模型（runs/<NAME>/train_summary.json 里已有 mAP50）会自动跳过；
  中途崩了 / 关了窗口，直接再 Run 一次即可，只会跑没完成的。

用法：
  1. PyCharm 里用 YOLO 这个 conda 解释器；
  2. 右键 compare_models.py → Run；
  3. 想只跑其中某几个：把下面 MODELS 里不要的项删掉/注释掉。
"""
from __future__ import annotations

import gc
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

# PyCharm 兜底：工程根下有同名目录 ultralytics（不是包），把真包所在目录放最前
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

# ============================ 配置区（按需修改）============================
DATA = str(ROOT / "data" / "yolo" / "data.yaml")
EPOCHS = 30
IMGSZ = 512
BATCH = 8          # 4G 显存：8 比 16 更稳；四个模型必须保持同一个 batch
DEVICE = "0"
WORKERS = 2        # 少开 dataloader 进程，更稳、省内存
SEED = 0
COOLDOWN_SEC = 20  # 两个模型之间歇多少秒，让 GPU 缓一下
SKIP_DONE = True   # 已跑完的模型自动跳过（断点续跑）

# (显示名, 权重路径, 结果目录名)
MODELS = [
    ("YOLO26n", str(ROOT / "yolo26n.pt"), "cmp_yolo26n_512"),
    ("YOLO11n", str(ROOT / "yolo11n.pt"), "cmp_yolo11n_512"),
    ("YOLOv8n", str(ROOT / "yolov8n.pt"), "cmp_yolov8n_512"),
    ("YOLO26s", str(ROOT / "yolo26s.pt"), "cmp_yolo26s_512"),
]
# =========================================================================


def _done(name: str) -> bool:
    """runs/<name>/train_summary.json 里已经有 mAP50 就认为跑完了。"""
    f = ROOT / "runs" / name / "train_summary.json"
    if not f.exists():
        return False
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return d.get("mAP50") is not None
    except Exception:
        return False


def _free_gpu():
    """训练完清一下显存缓存，打印当前占用。"""
    try:
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1024 ** 2
            print(f"[gpu] 显存缓存已清理（已分配 {used:.0f} MB）")
    except Exception:
        pass


def _param_count(weights: str):
    try:
        YOLO = importlib.import_module("ultralytics").YOLO
        m = YOLO(weights)
        n = sum(p.numel() for p in m.model.parameters())
        return round(n / 1e6, 2)
    except Exception:
        return None


def main():
    from train import run_train

    rows = []
    for i, (label, weights, name) in enumerate(MODELS):
        print("=" * 72)
        if SKIP_DONE and _done(name):
            s = json.loads((ROOT / "runs" / name / "train_summary.json").read_text(encoding="utf-8"))
            print(f"[{label}] 已完成（runs/{name}/train_summary.json 有指标），跳过")
            rows.append({
                "model": label, "name": name, "params_M": _param_count(weights),
                "P": s.get("precision"), "R": s.get("recall"),
                "mAP50": s.get("mAP50"), "mAP50-95": s.get("mAP50-95"),
                "train_seconds": s.get("train_seconds"),
            })
            continue

        w = Path(weights)
        print(f"[{label}] weights={w}")
        if not w.exists():
            print(f"  !! 找不到权重 {weights}，跳过 {label}")
            continue
        params = _param_count(str(w))
        t0 = time.time()
        try:
            s = run_train(model=str(w), data=DATA, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
                          device=DEVICE, workers=WORKERS, seed=SEED, name=name)
            rows.append({
                "model": label, "name": name, "params_M": params,
                "P": s.get("precision"), "R": s.get("recall"),
                "mAP50": s.get("mAP50"), "mAP50-95": s.get("mAP50-95"),
                "train_seconds": s.get("train_seconds"),
            })
        except Exception as e:  # noqa: BLE001
            print(f"  !! {label} 训练失败: {e}")
            print("     （CUDA out of memory → 把 BATCH 降到 4 再 Run；已完成的会自动跳过）")
        print(f"[{label}] 本模型用时 {(time.time() - t0) / 60:.1f} min")

        # 每跑完一个就落盘一次（崩了也不丢已完成的）
        out = ROOT / "runs" / "compare_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        _free_gpu()
        if i < len(MODELS) - 1:
            print(f"[cool] 休息 {COOLDOWN_SEC}s 再跑下一个…")
            time.sleep(COOLDOWN_SEC)

    print("\n" + "=" * 72)
    print("对比结果")
    print(f"{'模型':<9}{'参数(M)':>9}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>11}{'训练(s)':>10}")
    for r in rows:
        print(f"{r['model']:<9}{str(r['params_M']):>9}{str(r['P']):>8}{str(r['R']):>8}"
              f"{str(r['mAP50']):>9}{str(r['mAP50-95']):>11}{str(r['train_seconds']):>10}")

    out = ROOT / "runs" / "compare_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总已写入: {out}")


if __name__ == "__main__":
    main()
