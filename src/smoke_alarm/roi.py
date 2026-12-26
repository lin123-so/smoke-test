# -*- coding: utf-8 -*-
"""ROI 区域过滤：只有落在「禁烟区/危险区」多边形里的烟头才报警。

多边形坐标可写归一化 0~1（相对画面宽高）也可写像素；JSON/YAML 里是 [[x,y],...]。
判断用检测框中心点是否在多边形内（射线法，纯 Python 实现，不依赖 shapely）。
"""
from __future__ import annotations

from typing import List, Sequence


def point_in_poly(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if (yi > y) != (yj > y):
            x_at = (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
            if x < x_at:
                inside = not inside
        j = i
    return inside


class ROI:
    def __init__(self, polygons: List, enabled: bool = True):
        self.enabled = bool(enabled) and bool(polygons)
        self.polygons = [[(float(p[0]), float(p[1])) for p in poly] for poly in (polygons or [])]
        self.normalized = True
        for poly in self.polygons:
            for x, y in poly:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    self.normalized = False
                    break

    def contains_box(self, box, frame_w: int, frame_h: int) -> bool:
        """box=xyxy 像素；用框中心点判断。ROI 未启用时永远 True。"""
        if not self.enabled:
            return True
        cx = (float(box[0]) + float(box[2])) / 2.0
        cy = (float(box[1]) + float(box[3])) / 2.0
        for poly in self.polygons:
            if self.normalized:
                pts = [(x * frame_w, y * frame_h) for x, y in poly]
            else:
                pts = poly
            if point_in_poly(cx, cy, pts):
                return True
        return False
