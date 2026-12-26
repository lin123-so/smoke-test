# -*- coding: utf-8 -*-
"""极简 IoU 多目标跟踪器。

为什么需要：单帧检测会抖（漏一帧 / 框跳），直接按帧报警误报极高。
跟踪后得到稳定的 track_id，再交给 AlarmGate 做「连续命中 N 帧才算」的去抖。

实现：贪心 IoU 匹配 + 丢失容忍（max_age 帧），不依赖 lap / 额外包。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .detector import Detection


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


@dataclass
class Track:
    tid: int
    box: np.ndarray
    score: float
    cls: int
    label: str
    missed: int = 0
    age: int = 0
    hits: int = 0


class IoUTracker:
    def __init__(self, iou_thr: float = 0.3, max_age: int = 15):
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self.next_id = 1
        self.tracks: List[Track] = []

    def update(self, dets: List[Detection]) -> List[Track]:
        """输入本帧检测，返回本帧「匹配上」的轨迹列表（含新出生的）。"""
        matched_tracks: List[Track] = []
        matched_dets = set()
        used_tracks = set()

        if self.tracks and dets:
            pairs = []
            for ti, t in enumerate(self.tracks):
                for di, d in enumerate(dets):
                    if d.cls != t.cls:
                        continue
                    v = iou(t.box, d.box)
                    if v >= self.iou_thr:
                        pairs.append((v, ti, di))
            pairs.sort(key=lambda x: x[0], reverse=True)
            for v, ti, di in pairs:
                if ti in used_tracks or di in matched_dets:
                    continue
                t = self.tracks[ti]
                d = dets[di]
                t.box, t.score, t.label = d.box, d.score, d.label
                t.missed = 0
                t.age += 1
                t.hits += 1
                used_tracks.add(ti)
                matched_dets.add(di)
                matched_tracks.append(t)

        # 未匹配的轨迹：missed+1，超 age 丢弃
        alive = []
        for ti, t in enumerate(self.tracks):
            if ti in used_tracks:
                alive.append(t)
            else:
                t.missed += 1
                t.age += 1
                if t.missed <= self.max_age:
                    alive.append(t)
        self.tracks = alive

        # 未匹配的检测：新生轨迹
        for di, d in enumerate(dets):
            if di in matched_dets:
                continue
            t = Track(tid=self.next_id, box=d.box, score=d.score, cls=d.cls, label=d.label, hits=1, age=1)
            self.next_id += 1
            self.tracks.append(t)
            matched_tracks.append(t)

        return matched_tracks
