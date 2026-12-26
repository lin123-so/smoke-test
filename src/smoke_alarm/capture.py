# -*- coding: utf-8 -*-
"""视频源封装。

- LiveSource     : 摄像头 / RTSP。后台线程持续读帧，只保留「最新一帧」，防止缓冲积压导致画面延迟；
                   断流自动重连。read() 每次拿到的是自上次调用以来的最新帧。
- VideoFileSource: 本地视频文件，顺序逐帧读，不丢帧（离线验证 / 演示用）。

两者接口一致：start() / read(timeout) -> (frame, ts) | None / stop()。
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".flv", ".m4v", ".wmv"}


def normalize_source(src):
    """'0' -> 0（摄像头编号），'rtsp://...' 保持字符串。"""
    if isinstance(src, int):
        return src
    s = str(src).strip()
    if s.isdigit():
        return int(s)
    return s


def is_video_file(src) -> bool:
    if not isinstance(src, str):
        return False
    low = src.lower()
    if low.startswith(("rtsp://", "http://", "https://", "rtmp://")):
        return False
    return Path(src).suffix.lower() in VIDEO_EXTS


class VideoFileSource:
    """本地视频：顺序读取，不丢帧。"""

    def __init__(self, path: str):
        self.path = str(path)
        self.cap = None
        self.finished = False

    def start(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"打不开视频文件: {self.path}")

    def read(self, timeout=None):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        if not ok:
            self.finished = True
            return None
        return frame, time.time()

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.finished = True


class LiveSource:
    """摄像头 / RTSP：后台线程只保留最新帧。"""

    def __init__(self, source, reconnect_sec: float = 3.0):
        self.source = normalize_source(source)
        self.reconnect_sec = float(reconnect_sec)
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._consumed = 0
        self._finished = False
        self._thread = None
        self.last_error = None

    # -- 生命周期
    def start(self):
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    @property
    def finished(self) -> bool:
        return self._finished

    # -- 读帧
    def read(self, timeout=None):
        with self._cond:
            if self._seq == self._consumed and self._finished:
                return None
            self._cond.wait_for(
                lambda: self._seq != self._consumed or self._finished, timeout=timeout
            )
            if self._seq == self._consumed:
                return None
            self._consumed = self._seq
            return self._frame, self._ts

    # -- 后台
    def _open(self):
        if isinstance(self.source, str) and self.source.lower().startswith("rtsp://"):
            # 走 TCP，避免 UDP 丢包花屏；低延迟选项由 OpenCV 的 ffmpeg 后端读取
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _run(self):
        while not self._stop_event.is_set():
            cap = self._open()
            if not cap.isOpened():
                self.last_error = f"无法打开视频源: {self.source}"
                self._stop_event.wait(self.reconnect_sec)
                continue
            self.last_error = None
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._cond:
                    self._frame = frame
                    self._ts = time.time()
                    self._seq += 1
                    self._cond.notify_all()
            cap.release()
            if not self._stop_event.is_set():
                self._stop_event.wait(self.reconnect_sec)
        with self._cond:
            self._finished = True
            self._cond.notify_all()


def make_source(source, reconnect_sec: float = 3.0):
    """按 source 类型返回 LiveSource 或 VideoFileSource。"""
    if is_video_file(source):
        return VideoFileSource(source)
    return LiveSource(normalize_source(source), reconnect_sec=reconnect_sec)
