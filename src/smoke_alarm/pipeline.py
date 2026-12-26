# -*- coding: utf-8 -*-
"""SmokeAlarmPipeline —— 实时烟头检测报警主流程。

链路：
  capture(最新帧) → YOLO26 detect → IoU 跟踪 → ROI 过滤 → AlarmGate 去抖
  → 报警 (Console / JSONL 台账 / Webhook / Command) + 报警截图
  → 预览窗口（可选，画框 + FPS）

使用：
  from smoke_alarm.pipeline import SmokeAlarmPipeline
  stats = SmokeAlarmPipeline(cfg).run()
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .alarm import AlarmEvent, build_sinks, now_iso
from .capture import make_source
from .detector import Detector
from .gate import AlarmGate
from .roi import ROI
from .tracker import IoUTracker, iou


class SmokeAlarmPipeline:
    def __init__(self, cfg: dict, source=None, weights=None, show=None):
        self.cfg = cfg
        if source is not None:
            cfg["camera"]["source"] = source
        if weights is not None:
            cfg["model"]["weights"] = weights
        if show is not None:
            cfg["preview"]["show"] = show

        self.out_dir = Path(cfg["output"]["dir"])
        self.event_dir = self.out_dir / "events"
        self.event_dir.mkdir(parents=True, exist_ok=True)
        self._sinks = build_sinks(cfg, self.out_dir / "events.jsonl")

        m = cfg["model"]
        self.detector = Detector(
            weights=m["weights"], imgsz=int(m["imgsz"]), conf=float(m["conf"]),
            iou=float(m["iou"]), device=str(m["device"]), classes=m.get("classes"),
            conf_by_class=m.get("conf_by_class"),
        )
        self.tracker = IoUTracker(cfg["tracker"]["iou_thr"], cfg["tracker"]["max_age"])
        self.gate = AlarmGate(cfg["gate"]["hit_frames"], cfg["gate"]["window"], cfg["gate"]["cooldown_sec"])
        roi_cfg = cfg.get("roi", {})
        self.roi = ROI(roi_cfg.get("polygons", []), enabled=bool(roi_cfg.get("enabled", False)))
        self.source = make_source(cfg["camera"]["source"], float(cfg["camera"].get("reconnect_sec", 3.0)))
        self.camera_name = str(cfg["camera"]["source"])
        self._recent_alarms = []  # [(box, ts)] 最近报警的位置，用于抑制「跟踪 ID 切换导致同一位置重复报警」

    def _is_duplicate_alarm(self, box, now: float) -> bool:
        """同一位置在冷却期内已经报过 → 判定为重复（跟踪 ID 抖动会换新 ID，但框几乎重叠）。"""
        cd = float(self.gate.cooldown_sec)
        self._recent_alarms = [(b, ts) for b, ts in self._recent_alarms if now - ts < cd]
        for b, _ in self._recent_alarms:
            if iou(b, box) >= 0.4:
                return True
        return False

    # ------------------------------------------------------------------ 绘制
    def _draw(self, frame, tracks, triggered_ids, fps, frame_idx):
        vis = frame.copy()
        h, w = vis.shape[:2]

        # ROI 多边形（若启用）
        if self.roi.enabled:
            for poly in self.roi.polygons:
                pts = [(int(x * w), int(y * h)) if self.roi.normalized else (int(x), int(y)) for x, y in poly]
                cv2.polylines(vis, [np.array(pts, np.int32)], True, (0, 200, 255), 2)

        for t in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in t.box]
            color = (0, 0, 255) if t.tid in triggered_ids else (0, 255, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            txt = f"{t.label} {t.score:.2f} #{t.tid}"
            cv2.putText(vis, txt, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        head = f"FPS {fps:4.1f} | frame {frame_idx} | tracks {len(tracks)} | alarms {self.gate.total_fired}"
        cv2.rectangle(vis, (0, 0), (min(w, 430), 24), (0, 0, 0), -1)
        cv2.putText(vis, head, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    # ------------------------------------------------------------------ 报警
    def _fire(self, vis, track, ts: float) -> None:
        snap = ""
        if self.cfg["output"].get("save_snapshot", True):
            name = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(ts))}_t{track.tid}.jpg"
            p = self.event_dir / name
            cv2.imwrite(str(p), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
            snap = str(p)
        ev = AlarmEvent(
            ts=ts, time=now_iso(ts), camera=self.camera_name, label=track.label,
            score=float(track.score), track_id=int(track.tid),
            bbox=[round(float(v), 1) for v in track.box], snapshot=snap,
        )
        for s in self._sinks:
            try:
                s.send(ev)
            except Exception as e:  # 单个 sink 失败不影响主流程
                print(f"[WARN] sink {type(s).__name__} 失败: {e}")

    # ------------------------------------------------------------------ 主循环
    def run(self, max_seconds=None, quiet=False) -> dict:
        show = bool(self.cfg["preview"].get("show", True))
        self.source.start()

        t0 = time.time()
        frames = 0
        fps = 0.0
        fps_t0 = t0
        fps_n = 0
        stats = {"frames": 0, "events": 0, "seconds": 0.0, "fps": 0.0, "source": self.camera_name}
        try:
            while True:
                if max_seconds is not None and (time.time() - t0) > max_seconds:
                    break
                item = self.source.read(timeout=5.0)
                if item is None:
                    if getattr(self.source, "finished", False):
                        break
                    continue
                frame, ts = item
                frames += 1

                dets = self.detector.detect(frame)
                tracks = self.tracker.update(dets)

                now = time.time()
                triggered = []
                h, w = frame.shape[:2]
                for t in tracks:
                    if not self.roi.contains_box(t.box, w, h):
                        continue
                    if self.gate.update(t.tid, now):
                        if self._is_duplicate_alarm(t.box, now):
                            continue  # 同一位置刚报过（多为跟踪 ID 切换），跳过
                        triggered.append(t)
                        self._recent_alarms.append((t.box.copy(), now))

                vis = self._draw(frame, tracks, {t.tid for t in triggered}, fps, frames)

                for t in triggered:
                    self._fire(vis, t, ts)
                    stats["events"] += 1

                fps_n += 1
                if time.time() - fps_t0 >= 1.0:
                    fps = fps_n / (time.time() - fps_t0)
                    fps_t0, fps_n = time.time(), 0

                if show:
                    try:
                        cv2.imshow("smoke_alarm (q to quit)", vis)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), 27):
                            break
                    except Exception as e:  # 没有显示环境时自动关闭窗口
                        print(f"[WARN] imshow 不可用，已关闭预览: {e}")
                        show = False

                self.gate.prune(now)
        except KeyboardInterrupt:
            if not quiet:
                print("\n[smoke_alarm] 收到 Ctrl+C，退出。")
        finally:
            self.source.stop()
            if show:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

        stats["frames"] = frames
        stats["seconds"] = round(time.time() - t0, 2)
        stats["fps"] = round(frames / max(1e-6, stats["seconds"]), 2)
        if not quiet:
            print(f"[smoke_alarm] 结束: {stats}")
        return stats
