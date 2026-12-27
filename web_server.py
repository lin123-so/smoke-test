# -*- coding: utf-8 -*-
"""
web_server.py —— 香烟检测 Web 后端（FastAPI）

  * 托管 React 前端（web/dist，Vite 构建产物）
  * POST /api/detect/image   上传图片 → 检测 → 返回带框图(base64) + 框列表
  * WS   /ws/detect          浏览器摄像头逐帧 JPEG → 返回检测框
  * GET  /api/records        检测记录（图片上传 + 摄像头告警，按类别分条，最多 200 条）
  * GET  /api/records/<id>/image   记录缩略图
  * POST /api/records/clear  清空记录
  * GET  /api/overview       总览统计（今日/平均/24h 分布/类别分布/最新记录）
  * GET  /api/health, GET/POST /api/config

启动：双击项目根目录 start_web.bat（或 `python web_server.py`），浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import base64
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# PyCharm / 直接运行时兜底：保证 import ultralytics 命中真包（工程根下有同名目录）
_ULTRA_ROOT = ROOT.parent / "ultralytics"
if _ULTRA_ROOT.is_dir() and str(_ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(_ULTRA_ROOT))

from smoke_alarm.config import load_config  # noqa: E402
from smoke_alarm.detector import Detector  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "default.yaml"
DIST_DIR = ROOT / "web" / "dist"
REC_DIR = ROOT / "outputs" / "web" / "records"
REC_MAX = 200
CAM_REC_COOLDOWN = 6.0  # 摄像头同一类别多少秒内只记一条记录

_detector: Optional[Detector] = None
_model_meta: dict = {}
_lock = threading.Lock()

# ---- 检测记录（内存 + 缩略图文件） ----
_records: list = []
_records_lock = threading.Lock()
_record_seq = 0
_last_cam_record: dict = {}

# BGR 颜色：0 = cig_butt 橙，1 = smoking 红
_COLORS = {0: (0, 165, 255), 1: (72, 72, 255)}


# ------------------------------------------------------------------ 推理封装
def _load_detector():
    global _detector, _model_meta
    cfg = load_config(str(CONFIG_PATH))
    m = cfg["model"]
    w = Path(m["weights"])
    if not w.exists():
        raise FileNotFoundError(f"找不到模型权重: {w} —— 请先运行 train_baseline.py 训练")
    _detector = Detector(
        weights=str(w), imgsz=int(m["imgsz"]), conf=float(m["conf"]), iou=float(m["iou"]),
        device=str(m["device"]), classes=m.get("classes"), conf_by_class=m.get("conf_by_class"),
    )
    _model_meta = {"weights": str(w), "device": str(m["device"]), "imgsz": int(m["imgsz"])}
    print(f"[web] 模型已加载: {w}", flush=True)
    print(f"[web] names={_detector.names} conf={_detector.conf} conf_by_class={_detector.conf_by_class}", flush=True)


def _detect(frame):
    with _lock:
        return _detector.detect(frame)


def _det_list(dets):
    return [
        {"cls": int(d.cls), "label": d.label, "score": round(float(d.score), 4),
         "box": [round(float(v), 1) for v in d.box]}
        for d in dets
    ]


def _draw(frame, dets):
    img = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(float(v))) for v in d.box]
        color = _COLORS.get(int(d.cls), (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _encode_jpeg(img, quality=88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


# ------------------------------------------------------------------ 检测记录
def _save_thumb(vis_bgr, max_side: int = 640) -> bool:
    try:
        h, w = vis_bgr.shape[:2]
        s = max_side / max(h, w)
        if s < 1.0:
            vis_bgr = cv2.resize(vis_bgr, (max(1, int(w * s)), max(1, int(h * s))))
        REC_DIR.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(REC_DIR / f"{_record_seq}.jpg"), vis_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    except Exception:
        return False


def _add_record(source: str, label: str, score: float, latency_ms: float, vis):
    """新增一条检测记录（缩略图存 outputs/web/records/<id>.jpg）。"""
    global _record_seq
    with _records_lock:
        _record_seq += 1
        rid = _record_seq
        _save_thumb(vis)
        rec = {
            "id": rid,
            "ts": time.time(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,          # image | camera
            "label": label,
            "score": round(float(score), 4),
            "latency_ms": round(float(latency_ms), 1),
            "image": f"/api/records/{rid}/image",
        }
        _records.insert(0, rec)
        while len(_records) > REC_MAX:
            old = _records.pop()
            try:
                (REC_DIR / f"{old['id']}.jpg").unlink(missing_ok=True)
            except Exception:
                pass
    return rec


def _record_from_dets(source: str, dets, latency_ms: float, vis):
    """一次检测里按类别各记一条（同类别取最高分框）；摄像头记录带 6 秒冷却。"""
    if not dets:
        return
    by_label = {}
    for d in dets:
        if d.label not in by_label or d.score > by_label[d.label].score:
            by_label[d.label] = d
    now = time.time()
    for label, d in by_label.items():
        if source == "camera":
            if now - _last_cam_record.get(label, 0.0) < CAM_REC_COOLDOWN:
                continue
            _last_cam_record[label] = now
        _add_record(source, label, float(d.score), latency_ms, vis)


# ------------------------------------------------------------------ FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_detector()
    try:
        REC_DIR.mkdir(parents=True, exist_ok=True)
        for f in REC_DIR.glob("*.jpg"):
            f.unlink(missing_ok=True)
    except Exception:
        pass
    yield


app = FastAPI(title="Cigarette / Smoking Detection", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


def _config_payload() -> dict:
    d = _detector
    cuda = None
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    return {
        "ok": True,
        "model": _model_meta.get("weights", ""),
        "model_name": Path(_model_meta.get("weights", "")).name,
        "device": _model_meta.get("device", ""),
        "cuda": cuda,
        "imgsz": int(d.imgsz),
        "conf": float(d.conf),
        "iou": float(d.iou),
        "conf_by_class": {str(k): float(v) for k, v in d.conf_by_class.items()},
        "classes": list(d.classes) if d.classes is not None else None,
        "names": {str(k): v for k, v in d.names.items()},
    }


@app.get("/api/health")
def health():
    if _detector is None:
        return JSONResponse({"ok": False, "error": "model not loaded"}, status_code=503)
    return _config_payload()


class ConfigPatch(BaseModel):
    conf: Optional[float] = None
    conf_by_class: Optional[dict[str, float]] = None
    iou: Optional[float] = None


@app.post("/api/config")
def update_config(p: ConfigPatch):
    if _detector is None:
        return JSONResponse({"ok": False, "error": "model not loaded"}, status_code=503)
    with _lock:
        if p.conf is not None:
            _detector.conf = float(min(max(p.conf, 0.01), 0.99))
        if p.iou is not None:
            _detector.iou = float(min(max(p.iou, 0.05), 0.95))
        if p.conf_by_class is not None:
            _detector.conf_by_class = {int(k): float(min(max(v, 0.01), 0.99))
                                       for k, v in p.conf_by_class.items()}
    return _config_payload()


@app.post("/api/detect/image")
async def detect_image(file: UploadFile = File(...)):
    t0 = time.time()
    raw = await file.read()
    if not raw:
        return JSONResponse({"ok": False, "error": "空文件"}, status_code=400)
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"ok": False, "error": "无法解码这张图片（jpg/png 都可以）"}, status_code=400)
    dets = await run_in_threadpool(_detect, frame)
    vis = _draw(frame, dets)
    elapsed = (time.time() - t0) * 1000
    jpg = _encode_jpeg(vis, 88)
    b64 = base64.b64encode(jpg).decode("ascii")
    h, w = frame.shape[:2]
    if dets:
        _record_from_dets("image", dets, elapsed, vis)
    return {
        "ok": True,
        "width": int(w), "height": int(h),
        "elapsed_ms": round(elapsed, 1),
        "detections": _det_list(dets),
        "annotated": "data:image/jpeg;base64," + b64,
    }


@app.websocket("/ws/detect")
async def ws_detect(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                await ws.send_json({"ok": False, "error": "decode failed"})
                continue
            t0 = time.time()
            dets = await run_in_threadpool(_detect, frame)
            elapsed = (time.time() - t0) * 1000
            h, w = frame.shape[:2]
            if dets:
                try:
                    vis = _draw(frame, dets)
                    _record_from_dets("camera", dets, elapsed, vis)
                except Exception:
                    pass
            await ws.send_json({
                "ok": True, "w": int(w), "h": int(h),
                "elapsed_ms": round(elapsed, 1),
                "detections": _det_list(dets),
            })
    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await ws.close()
        except Exception:
            pass


# ------------------------------------------------------------------ 记录 / 总览
@app.get("/api/records")
def list_records(label: str | None = None, source: str | None = None, limit: int = 100):
    with _records_lock:
        rs = list(_records)
    if label:
        rs = [r for r in rs if r["label"] == label]
    if source:
        rs = [r for r in rs if r["source"] == source]
    return {"ok": True, "total": len(rs), "records": rs[:max(1, min(limit, 500))]}


@app.get("/api/records/{rid}/image")
def record_image(rid: int):
    p = REC_DIR / f"{rid}.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="record image not found")
    return FileResponse(str(p), media_type="image/jpeg")


@app.post("/api/records/clear")
def clear_records():
    with _records_lock:
        _records.clear()
        try:
            for f in REC_DIR.glob("*.jpg"):
                f.unlink(missing_ok=True)
        except Exception:
            pass
    return {"ok": True}


@app.get("/api/overview")
def overview():
    now = time.time()
    today = time.strftime("%Y-%m-%d")
    with _records_lock:
        rs = list(_records)
    todays = [r for r in rs if r["time"].startswith(today)]
    hourly = [0] * 24
    for r in rs:
        if 0 <= now - r["ts"] < 86400:
            hourly[int(time.localtime(r["ts"]).tm_hour)] += 1
    c0 = sum(1 for r in rs if r["label"] == "cig_butt")
    c1 = sum(1 for r in rs if r["label"] == "smoking")
    confs = [r["score"] for r in rs if r.get("score")]
    lats = [r["latency_ms"] for r in rs if r.get("latency_ms")]
    return {
        "ok": True,
        "total": len(rs),
        "today": len(todays),
        "smoking_today": sum(1 for r in todays if r["label"] == "smoking"),
        "avg_conf": round(sum(confs) / len(confs), 3) if confs else 0,
        "avg_latency": round(sum(lats) / len(lats), 1) if lats else 0,
        "hourly": hourly,
        "class_dist": {"cig_butt": c0, "smoking": c1},
        "recent": rs[:8],
    }


# ------------------------------------------------------------------ 静态前端
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="web")
else:
    @app.get("/")
    def _no_frontend():
        return JSONResponse({"ok": True, "msg": "前端还没构建：在 web 目录执行 npm install && npm run build"})


def _start_https_thread(port: int = 8443) -> bool:
    """如有 certs/server.crt + server.key，就在 8443 起 HTTPS 监听（第二个端口）。

    浏览器只在 https:// 或 localhost 下开放 getUserMedia（摄像头）；
    别的机器用 http://<IP>:8000 打开时摄像头会被浏览器禁用，改用 https://<IP>:8443 即可。
    """
    cert = ROOT / "certs" / "server.crt"
    key = ROOT / "certs" / "server.key"
    if not (cert.exists() and key.exists()):
        return False
    try:
        import uvicorn

        cfg = uvicorn.Config(app, host="0.0.0.0", port=port, ssl_certfile=str(cert),
                             ssl_keyfile=str(key), log_level="warning", lifespan="off")
        srv = uvicorn.Server(cfg)
        threading.Thread(target=srv.run, daemon=True, name="https-8443").start()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[web] HTTPS 监听启动失败: {e}", flush=True)
        return False


if __name__ == "__main__":
    import uvicorn

    if _start_https_thread(8443):
        print("[web] HTTP  : http://127.0.0.1:8000  /  http://<本机IP>:8000", flush=True)
        print("[web] HTTPS : https://<本机IP>:8443  (其他机器要用摄像头请用这个；自签名证书，首次访问点“高级→继续前往”)", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
