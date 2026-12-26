# -*- coding: utf-8 -*-
"""
run_camera.py — 烟头实时检测 + 弹窗报警 入口

在 PyCharm 里：右键 → Run 即可（不需要任何终端参数）。
默认读 configs/default.yaml：
    camera.source = "0"（本机摄像头）
    model.weights = runs\\baseline_yolo26n_512\\weights\\best.pt
    alarm.popup = true（弹窗提醒）, preview.show = true（预览窗）

想换摄像头地址 / 权重 / 阈值 / ROI：直接编辑 configs/default.yaml，再 Run 本文件。
依然支持命令行参数（可选）：--source 0|rtsp://...|视频路径  --weights ...  --no-show  --check
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "src"))

# PyCharm 会把工程根 E:\JetBrains\yolo 加进 sys.path；那个目录下正好有个叫 ultralytics 的子目录（是仓库根，不是包），
# 可能让 `import ultralytics` 解析成“命名空间目录”而不是真包。把真正的包所在目录放到最前面兜底。
_ULTRA_ROOT = _HERE.parent / "ultralytics"
if _ULTRA_ROOT.is_dir():
    sys.path.insert(0, str(_ULTRA_ROOT))

from smoke_alarm.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
