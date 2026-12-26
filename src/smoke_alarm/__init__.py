# -*- coding: utf-8 -*-
"""smoke_alarm —— 烟头实时检测报警流水线（RTSP/摄像头 → YOLO26 → 跟踪 → 去抖 → 报警）。"""
import sys
from pathlib import Path

# PyCharm 兜底：工程根 E:\JetBrains\yolo 下有同名目录 ultralytics（不是包），
# 会把 `import ultralytics` 变成命名空间包 → 这里把真包所在目录放到 sys.path 最前面。
_ULTRA_ROOT = Path(__file__).resolve().parents[3] / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

__version__ = "0.1.0"
