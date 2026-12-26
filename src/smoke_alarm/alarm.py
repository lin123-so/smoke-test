# -*- coding: utf-8 -*-
"""报警输出层：AlarmSink 可插拔。

已实现：
  ConsoleSink  —— 控制台打印
  JsonlSink    —— 追加一行 JSON 到 outputs/events.jsonl（事件台账，含截图路径）
  WebhookSink  —— POST 到企业微信/钉钉机器人 webhook（带文本消息）
  CommandSink  —— 执行一条命令（用于接声光报警器 / 继电器 / 短信网关脚本），
                  事件 JSON 通过环境变量 SMOKE_ALARM_EVENT 传入

报警形式「待定」就靠这一层：配置文件里加/换 sink 即可，不动主流程。
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class AlarmEvent:
    ts: float
    time: str
    camera: str
    label: str
    score: float
    track_id: int
    bbox: list = field(default_factory=list)
    snapshot: str = ""
    level: str = "L2"

    def to_dict(self) -> dict:
        return asdict(self)


class ConsoleSink:
    def send(self, ev: AlarmEvent) -> None:
        print(f"[ALARM] {ev.time} camera={ev.camera} {ev.label} score={ev.score:.2f} "
              f"track={ev.track_id} snapshot={ev.snapshot}")


class PopupSink:
    """Windows 弹窗提醒（tkinter，当前默认的唯一报警形式）。

    * 独立 daemon 线程 + 队列：弹窗不阻塞检测主循环；
    * 短的告警风暴会合并成一个窗口（「检测到 N 个烟头」）；
    * 窗口置顶，自动在 auto_close_sec 秒后关闭，也可以点「知道了」关闭；
    * 没有图形界面 / 没有 tkinter 时退化为控制台打印，不会让程序崩。
    """

    def __init__(self, title: str = "烟头报警", auto_close_sec: float = 15.0):
        self.title = title
        self.auto_close_sec = float(auto_close_sec)
        self._q: "queue.Queue" = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()
        self.shown = 0

    def send(self, ev: AlarmEvent) -> None:
        self._q.put(ev)
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="alarm-popup", daemon=True)
                self._thread.start()

    def _fallback(self, ev: AlarmEvent) -> None:
        print(f"[POPUP-FALLBACK] {ev.time} camera={ev.camera} {ev.label} "
              f"score={ev.score:.2f} track={ev.track_id} snapshot={ev.snapshot}")

    def _loop(self) -> None:
        try:
            import tkinter as tk
        except Exception as e:
            print(f"[WARN] 弹窗不可用（无 tkinter）: {e}")
            while not self._q.empty():
                self._fallback(self._q.get())
            return
        try:
            root = tk.Tk()
        except Exception as e:
            print(f"[WARN] 弹窗不可用（无法创建窗口）: {e}")
            while not self._q.empty():
                self._fallback(self._q.get())
            return
        root.withdraw()
        win = None

        def safe_destroy(w):
            try:
                w.destroy()
            except Exception:
                pass

        while True:
            try:
                ev = self._q.get(timeout=0.2)
            except queue.Empty:
                try:
                    root.update()
                except Exception:
                    break
                continue

            # 把已经排队的报警合并进同一个弹窗
            batch = [ev]
            while True:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break

            top = max(batch, key=lambda e: e.score)
            # 按类别统计（cig_butt / smoking），弹窗显示「检测到：cig_butt×1、smoking×2」
            label_cnt = {}
            for e in batch:
                label_cnt[e.label] = label_cnt.get(e.label, 0) + 1
            label_desc = "、".join(f"{k}×{v}" for k, v in label_cnt.items())
            lines = [
                f"检测到：{label_desc}",
                "",
                f"摄像头: {top.camera}",
                f"时间:   {top.time}",
                f"最高置信度: {top.score:.2f}   轨迹ID: {top.track_id}",
            ]
            if top.snapshot:
                lines.append(f"截图:   {top.snapshot}")
            text = "\n".join(lines)

            if win is not None:
                safe_destroy(win)
            win = tk.Toplevel(root)
            win.title(self.title)
            try:
                win.attributes("-topmost", True)
            except Exception:
                pass
            win.configure(bg="#7a0b0b")
            tk.Label(win, text="烟头 / 吸烟 报警", font=("Microsoft YaHei", 22, "bold"),
                     fg="white", bg="#7a0b0b").pack(padx=36, pady=(20, 4))
            tk.Label(win, text=text, font=("Microsoft YaHei", 12), fg="white", bg="#7a0b0b",
                     justify="left").pack(padx=36, pady=8)
            tk.Button(win, text="知道了", font=("Microsoft YaHei", 12), command=win.destroy,
                      bg="#ffcc00", fg="#222222").pack(pady=(4, 18), padx=36, ipadx=24)
            win.after(int(self.auto_close_sec * 1000), lambda w=win: safe_destroy(w))
            try:
                win.lift()
            except Exception:
                pass
            self.shown += 1
            try:
                root.update()
            except Exception:
                break


class JsonlSink:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def send(self, ev: AlarmEvent) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")


class WebhookSink:
    """企业微信/钉钉群机器人文本消息（通用 text 格式，两者都兼容）。"""

    def __init__(self, url: str, timeout: float = 3.0):
        self.url = url
        self.timeout = timeout

    def send(self, ev: AlarmEvent) -> None:
        text = (f"【烟头报警】{ev.time} 摄像头={ev.camera} 类别={ev.label} "
                f"置信度={ev.score:.2f} 轨迹={ev.track_id}")
        if ev.snapshot:
            text += f"\n截图: {ev.snapshot}"
        payload = json.dumps({"msgtype": "text", "text": {"content": text}}).encode("utf-8")
        req = urllib.request.Request(self.url, data=payload,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except Exception as e:  # 网络失败不能把主流程打挂
            print(f"[WARN] webhook 发送失败: {e}")


class CommandSink:
    """执行外部命令（声光报警器 / 继电器板 / 短信脚本…）。"""

    def __init__(self, command: str):
        self.command = command

    def send(self, ev: AlarmEvent) -> None:
        env = dict(os.environ)
        env["SMOKE_ALARM_EVENT"] = json.dumps(ev.to_dict(), ensure_ascii=False)
        try:
            subprocess.Popen(self.command, shell=True, env=env)
        except Exception as e:
            print(f"[WARN] command sink 执行失败: {e}")


def build_sinks(cfg: dict, event_log: Path) -> list:
    """按配置组装报警输出。当前默认只做「弹窗提醒」，其余 sink 保留但默认关闭。"""
    sinks = []
    alarm = cfg.get("alarm", {})
    if alarm.get("popup", True):
        sinks.append(PopupSink(auto_close_sec=float(alarm.get("popup_auto_close_sec", 15))))
    if alarm.get("console", True):
        sinks.append(ConsoleSink())
    sinks.append(JsonlSink(str(event_log)))  # 事件台账（记录证据，不算报警形式）
    # 以后要接声光报警器 / 企业微信，把下面两项填上即可，代码不用动
    if alarm.get("webhook_url"):
        sinks.append(WebhookSink(alarm["webhook_url"]))
    if alarm.get("command"):
        sinks.append(CommandSink(alarm["command"]))
    return sinks


def now_iso(ts: Optional[float] = None) -> str:
    t = datetime.fromtimestamp(ts if ts is not None else time.time())
    return t.strftime("%Y-%m-%d %H:%M:%S")
