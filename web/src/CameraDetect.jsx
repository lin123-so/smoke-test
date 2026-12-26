import { useCallback, useEffect, useRef, useState } from 'react'

const COLORS = { cig_butt: '#f59e0b', smoking: '#fb7185' }
const colorOf = (l) => COLORS[l] || '#22c55e'

function countByLabel(dets) {
  const m = {}
  for (const d of dets || []) m[d.label] = (m[d.label] || 0) + 1
  return m
}

export default function CameraDetect() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const workRef = useRef(null)
  const wsRef = useRef(null)
  const streamRef = useRef(null)
  const runningRef = useRef(false)
  const timerRef = useRef(null)
  const fpsRef = useRef({ n: 0, t: 0 })
  const prevNRef = useRef(0)
  const audioRef = useRef(null)
  const soundRef = useRef(true)

  const [on, setOn] = useState(false)
  const [err, setErr] = useState('')
  const [stats, setStats] = useState({ fps: 0, latency: null })
  const [dets, setDets] = useState([])
  const [recent, setRecent] = useState([])
  const [sound, setSound] = useState(true)

  const beep = () => {
    try {
      const a = audioRef.current
      if (!a) return
      const o = a.createOscillator()
      const g = a.createGain()
      o.type = 'sine'
      o.frequency.value = 880
      g.gain.value = 0.05
      o.connect(g)
      g.connect(a.destination)
      o.start()
      o.stop(a.currentTime + 0.18)
    } catch { /* ignore */ }
  }

  const drawOverlay = (detections, respW, respH) => {
    const c = canvasRef.current
    const v = videoRef.current
    if (!c || !v) return
    const cw = v.videoWidth || 640
    const ch = v.videoHeight || 480
    if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch }
    const ctx = c.getContext('2d')
    ctx.clearRect(0, 0, cw, ch)
    if (!detections || !detections.length) return
    const sx = cw / (respW || cw)
    const sy = ch / (respH || ch)
    const fs = Math.max(13, Math.round(cw / 34))
    for (const d of detections) {
      const [x1, y1, x2, y2] = d.box
      const X = x1 * sx
      const Y = y1 * sy
      const W = (x2 - x1) * sx
      const H = (y2 - y1) * sy
      const color = colorOf(d.label)
      ctx.lineWidth = Math.max(2, Math.round(cw / 320))
      ctx.strokeStyle = color
      ctx.strokeRect(X, Y, W, H)
      const text = d.label + ' ' + d.score.toFixed(2)
      ctx.font = 'bold ' + fs + 'px "Microsoft YaHei", Arial, sans-serif'
      const tw = ctx.measureText(text).width
      ctx.fillStyle = color
      ctx.fillRect(X, Math.max(0, Y - fs - 6), tw + 10, fs + 6)
      ctx.fillStyle = '#111'
      ctx.fillText(text, X + 5, Math.max(fs, Y - 5))
    }
  }

  const stop = useCallback(() => {
    runningRef.current = false
    if (timerRef.current) { clearTimeout(timerRef.current); timerRef.current = null }
    const ws = wsRef.current
    wsRef.current = null
    if (ws) { try { ws.onclose = null; ws.onmessage = null; ws.close() } catch { /* ignore */ } }
    const s = streamRef.current
    streamRef.current = null
    if (s) s.getTracks().forEach((t) => t.stop())
    const v = videoRef.current
    if (v) { try { v.srcObject = null } catch { /* ignore */ } }
    setOn(false)
    setDets([])
    setStats({ fps: 0, latency: null })
    prevNRef.current = 0
    const c = canvasRef.current
    if (c) { const ctx = c.getContext('2d'); ctx.clearRect(0, 0, c.width, c.height) }
  }, [])

  useEffect(() => () => stop(), [stop])

  const loop = () => {
    if (!runningRef.current) return
    const v = videoRef.current
    const wc = workRef.current
    const ws = wsRef.current
    if (v && wc && v.readyState >= 2 && ws && ws.readyState === 1) {
      const vw = v.videoWidth
      const vh = v.videoHeight
      if (vw && vh) {
        const W = 480
        const H = Math.round(W * vh / vw)
        wc.width = W
        wc.height = H
        const ctx = wc.getContext('2d')
        ctx.drawImage(v, 0, 0, W, H)
        wc.toBlob((blob) => {
          if (blob && ws.readyState === 1) ws.send(blob)
        }, 'image/jpeg', 0.72)
      }
    }
    timerRef.current = setTimeout(loop, 110) // ~9 fps
  }

  const start = async () => {
    setErr('')
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('浏览器不支持 getUserMedia（需要 http://127.0.0.1 或 https）')
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      const v = videoRef.current
      if (v) {
        v.srcObject = stream
        try { await v.play() } catch { /* ignore */ }
      }
      try {
        const AC = window.AudioContext || window.webkitAudioContext
        if (AC && !audioRef.current) audioRef.current = new AC()
      } catch { /* ignore */ }

      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(proto + '://' + location.host + '/ws/detect')
      ws.binaryType = 'arraybuffer'
      wsRef.current = ws

      ws.onopen = () => {
        runningRef.current = true
        setOn(true)
        fpsRef.current = { n: 0, t: 0 }
        loop()
      }
      ws.onmessage = (ev) => {
        let j
        try { j = JSON.parse(ev.data) } catch { return }
        if (!j.ok) return
        const dl = j.detections || []
        setStats((s) => ({ ...s, latency: j.elapsed_ms }))
        setDets(dl)
        drawOverlay(dl, j.w, j.h)

        // FPS
        const now = performance.now()
        const f = fpsRef.current
        f.n += 1
        if (!f.t) f.t = now
        if (now - f.t >= 1000) {
          const fps = Math.round((f.n * 1000) / (now - f.t))
          f.n = 0
          f.t = now
          setStats((s) => ({ ...s, fps }))
        }

        // 报警记录 + 声音
        if (dl.length > 0) {
          const top = dl.reduce((a, b) => (b.score > a.score ? b : a))
          const ts = Date.now()
          setRecent((prev) => {
            if (prev[0] && prev[0].label === top.label && ts - prev[0].ts < 3000) return prev
            return [{ label: top.label, score: top.score, ts }, ...prev].slice(0, 20)
          })
          if (soundRef.current && prevNRef.current === 0) beep()
          prevNRef.current = dl.length
        } else {
          prevNRef.current = 0
        }
      }
      ws.onerror = () => setErr('WebSocket 连接失败：后端在运行吗？')
      ws.onclose = () => {
        runningRef.current = false
        setOn(false)
      }
    } catch (e) {
      setErr('打开摄像头失败：' + (e.message || e))
      stop()
    }
  }

  const toggleSound = (checked) => {
    setSound(checked)
    soundRef.current = checked
  }

  const counts = countByLabel(dets)

  return (
    <div className="cam-tab">
      <div className="cam-stage">
        <video ref={videoRef} className="cam-video" playsInline muted autoPlay />
        <canvas ref={canvasRef} className="cam-overlay" width={640} height={480} />
        <canvas ref={workRef} style={{ display: 'none' }} />
        {on && <div className="cam-rec">● REC</div>}
        {!on && (
          <div className="cam-placeholder">
            <div className="cam-placeholder-icon">📷</div>
            <div>摄像头未开启</div>
            <div className="muted">点右侧「打开摄像头」，浏览器会请求摄像头权限</div>
          </div>
        )}
        {dets.length > 0 && (
          <div className="cam-alarm">
            ⚠ 检测到：
            {Object.entries(counts).map(([k, v]) => (
              <span key={k} className="chip" style={{ background: colorOf(k) }}>{k} × {v}</span>
            ))}
          </div>
        )}
      </div>

      <div className="cam-side">
        <div className="card">
          <div className="btnrow">
            {!on ? (
              <button className="btn primary" onClick={start}>▶ 打开摄像头</button>
            ) : (
              <button className="btn danger" onClick={stop}>■ 停止</button>
            )}
            <label className="chk">
              <input type="checkbox" checked={sound} onChange={(e) => toggleSound(e.target.checked)} />
              声音提示
            </label>
          </div>
          {err && <div className="banner err">{err}</div>}
          <div className="statrow">
            <div className="stat"><div className="stat-v">{stats.fps}</div><div className="stat-k">FPS</div></div>
            <div className="stat"><div className="stat-v">{stats.latency == null ? '—' : stats.latency + ' ms'}</div><div className="stat-k">推理延迟</div></div>
            <div className="stat"><div className="stat-v">{dets.length}</div><div className="stat-k">当前检出</div></div>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><span>当前检测框</span><span className="muted">{dets.length} 个</span></div>
          {dets.length === 0 ? (
            <div className="empty">暂无</div>
          ) : (
            <table className="tbl">
              <thead><tr><th>类别</th><th>置信度</th></tr></thead>
              <tbody>
                {dets.map((d, i) => (
                  <tr key={i}>
                    <td><span className="dot" style={{ background: colorOf(d.label) }} />{d.label}</td>
                    <td>{d.score.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="card">
          <div className="card-head"><span>报警记录</span><span className="muted">最近 20 条</span></div>
          {recent.length === 0 ? (
            <div className="empty">暂无报警</div>
          ) : (
            <ul className="recent">
              {recent.map((r, i) => (
                <li key={i}>
                  <span className="dot" style={{ background: colorOf(r.label) }} />
                  <span className="recent-label">{r.label}</span>
                  <span className="muted">{r.score.toFixed(2)}</span>
                  <span className="muted recent-time">{new Date(r.ts).toLocaleTimeString()}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  )
}
