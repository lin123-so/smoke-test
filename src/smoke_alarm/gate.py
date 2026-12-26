# -*- coding: utf-8 -*-
"""AlarmGate —— 去抖 / 冷却状态机。

规则：
  * 同一 track_id 每被检测到 1 帧记 1 次命中；
  * 最近 `window` 次命中里累计 >= `hit_frames` 次 → 触发报警；
  * 同一 track_id 触发后 `cooldown_sec` 秒内不再重复触发。

作用：把「单帧误检」挡在门外。单帧误检不会连续 N 帧出现在同一位置，跟踪 ID 也串不起来。
"""
from __future__ import annotations

from collections import defaultdict, deque


class AlarmGate:
    def __init__(self, hit_frames: int = 3, window: int = 5, cooldown_sec: float = 120.0):
        self.hit_frames = max(1, int(hit_frames))
        self.window = max(self.hit_frames, int(window))
        self.cooldown_sec = float(cooldown_sec)
        self._hist = defaultdict(lambda: deque(maxlen=self.window))
        self._last_alarm = {}
        self.total_fired = 0
        self._last_seen = {}

    def update(self, track_id: int, now: float) -> bool:
        """喂入一次「该轨迹本帧被检测到」的观测；返回是否应该触发报警。"""
        dq = self._hist[track_id]
        dq.append(1)
        self._last_seen[track_id] = now
        if sum(dq) < self.hit_frames:
            return False
        if now - self._last_alarm.get(track_id, -1e18) < self.cooldown_sec:
            return False
        self._last_alarm[track_id] = now
        self.total_fired += 1
        return True

    def prune(self, now: float, idle_sec: float = 600.0) -> None:
        """清理很久没出现的轨迹状态，防止内存增长。"""
        stale = [tid for tid, t in self._last_seen.items() if now - t > idle_sec]
        for tid in stale:
            self._hist.pop(tid, None)
            self._last_alarm.pop(tid, None)
            self._last_seen.pop(tid, None)
