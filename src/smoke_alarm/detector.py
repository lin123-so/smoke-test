# -*- coding: utf-8 -*-
"""YOLO26 检测封装：把 ultralytics 的 Results 解析成简单的 Detection 列表。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    box: np.ndarray  # xyxy, 像素
    score: float
    cls: int
    label: str


class Detector:
    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.35, iou: float = 0.5,
                 device: str = "0", classes: Optional[List[int]] = None,
                 conf_by_class: Optional[dict] = None):
        import importlib

        self.model = importlib.import_module("ultralytics").YOLO(weights)
        self.names = dict(self.model.names)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.classes = classes
        # 按类别覆盖置信度阈值，如 {1: 0.35} 表示 smoking 用 0.35，其它类仍用 conf
        self.conf_by_class = {int(k): float(v) for k, v in (conf_by_class or {}).items()}

    def _threshold(self, cls: int) -> float:
        return float(self.conf_by_class.get(int(cls), self.conf))

    def detect(self, frame) -> List[Detection]:
        # 先用「所有阈值里最宽松的那个」去预测，再逐框按类过滤
        pred_conf = min([self.conf, *self.conf_by_class.values()]) if self.conf_by_class else self.conf
        res = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=pred_conf,
            iou=self.iou,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        out = []
        for b, s, c in zip(xyxy, confs, clss):
            if float(s) < self._threshold(int(c)):
                continue
            out.append(Detection(box=b.astype(np.float32), score=float(s), cls=int(c),
                                 label=self.names.get(int(c), str(c))))
        return out
