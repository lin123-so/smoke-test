# -*- coding: utf-8 -*-
"""命令行入口：python run_camera.py [--config ...] [--source 0] [--weights ...] [--check]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ROOT, load_config


def _check(cfg: dict) -> int:
    ok = True
    w = Path(cfg["model"]["weights"])
    print(f"[check] 权重: {w}  ->  {'存在' if w.exists() else '不存在 !!'}")
    ok &= w.exists()
    try:
        import importlib

        import cv2
        import torch

        ultra = importlib.import_module("ultralytics")
        print(f"[check] opencv={cv2.__version__}  torch={torch.__version__}  ultralytics={ultra.__version__}")
        print(f"[check] cuda available={torch.cuda.is_available()}  device={cfg['model']['device']}")
    except Exception as e:
        print(f"[check] 依赖导入失败: {e}")
        ok = False
    src = cfg["camera"]["source"]
    print(f"[check] source={src}")
    print(f"[check] imgsz={cfg['model']['imgsz']} conf={cfg['model']['conf']} iou={cfg['model']['iou']}")
    print(f"[check] gate={cfg['gate']}  roi_enabled={cfg['roi'].get('enabled')}")
    print("[check] 结果:", "OK" if ok else "有问题")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="smoke_alarm", description="烟头实时检测报警 / RTSP 摄像头流水线")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"), help="配置文件路径")
    ap.add_argument("--source", default=None, help="覆盖 camera.source：0=摄像头, rtsp://..., 或视频文件")
    ap.add_argument("--weights", default=None, help="覆盖 model.weights")
    ap.add_argument("--show", dest="show", action="store_true", default=None, help="显示实时预览窗口")
    ap.add_argument("--no-show", dest="show", action="store_false", help="不显示预览窗口")
    ap.add_argument("--max-seconds", type=float, default=None, help="最多运行多少秒后退出")
    ap.add_argument("--check", action="store_true", help="自检配置/权重/依赖")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    if args.weights is not None:
        cfg["model"]["weights"] = args.weights
    if args.show is not None:
        cfg["preview"]["show"] = args.show

    if args.check:
        sys.exit(_check(cfg))

    w = Path(cfg["model"]["weights"])
    if not w.exists():
        print(f"[错误] 找不到模型权重: {w}")
        print("  → 先在 PyCharm 里右键运行 train_baseline.py 训练模型；")
        print("  → 或把 configs/default.yaml 里的 model.weights 改成已存在的 best.pt。")
        sys.exit(1)

    from .pipeline import SmokeAlarmPipeline

    p = SmokeAlarmPipeline(cfg)
    p.run(max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
