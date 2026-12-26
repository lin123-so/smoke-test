# -*- coding: utf-8 -*-
"""配置加载：默认值 + 用户 YAML，支持点号路径覆盖（如 --source / --weights 在 CLI 里直接改 dict）。"""
from __future__ import annotations

import copy
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read_yaml(path: Path) -> dict:
    """读 YAML：有 PyYAML 用 PyYAML；YOLO 这个 conda 环境里没装 PyYAML，
    就用 ultralytics 自带的最小 YAML 读取器（ultralytics.utils.YAML），不额外装包。
    这里用 importlib 动态导入，避免 PyCharm 对“环境里没装 yaml”画红线。"""
    try:
        yaml_mod = importlib.import_module("yaml")
        return yaml_mod.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        utils = importlib.import_module("ultralytics.utils")
        return utils.YAML.load(str(path)) or {}


DEFAULTS = {
    "camera": {
        "source": "0",
        "reconnect_sec": 3.0,
    },
    "model": {
        "weights": str(ROOT / "runs" / "baseline_yolo26n_512" / "weights" / "best.pt"),
        "imgsz": 640,
        "conf": 0.35,
        "conf_by_class": {},   # 按类别覆盖阈值，如 {1: 0.35}
        "iou": 0.5,
        "device": "0",
        "classes": [0, 1],   # 0 = cig_butt, 1 = smoking
    },
    "roi": {
        "enabled": False,
        "polygons": [],
    },
    "tracker": {
        "iou_thr": 0.3,
        "max_age": 15,
    },
    "gate": {
        "hit_frames": 3,
        "window": 5,
        "cooldown_sec": 120.0,
    },
    "alarm": {
        "popup": True,               # 报警形式：弹窗提醒（当前唯一启用的报警方式）
        "popup_auto_close_sec": 15,  # 弹窗自动关闭秒数
        "console": True,             # 控制台日志
        "webhook_url": "",           # 预留：企业微信/钉钉
        "command": "",               # 预留：声光报警器/继电器脚本
    },
    "output": {
        "dir": str(ROOT / "outputs"),
        "save_snapshot": True,
    },
    "preview": {
        "show": True,
    },
}


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"配置文件不存在: {p}")
        user = _read_yaml(p)
        _deep_update(cfg, user)
    return cfg
