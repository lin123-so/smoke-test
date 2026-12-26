import { useCallback, useRef, useState } from 'react'

const COLORS = { cig_butt: '#f59e0b', smoking: '#fb7185' }
const colorOf = (l) => COLORS[l] || '#22c55e'

function countByLabel(dets) {
  const m = {}
  for (const d of dets || []) m[d.label] = (m[d.label] || 0) + 1
  return m
}

export default function ImageDetect() {
  const inputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState(null)
  const [err, setErr] = useState('')
  const [fileName, setFileName] = useState('')
  const [copied, setCopied] = useState('')

  const run = useCallback(async (file) => {
    if (!file) return
    if (file.type && !file.type.startsWith('image/')) {
      setErr('请拖入图片文件（jpg / png / webp）')
      return
    }
    setBusy(true)
    setErr('')
    setRes(null)
    setFileName(file.name)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const r = await fetch('/api/detect/image', { method: 'POST', body: fd })
      const j = await r.json()
      if (!r.ok || !j.ok) throw new Error(j.error || 'HTTP ' + r.status)
      setRes(j)
    } catch (e) {
      setErr('检测失败：' + (e.message || e))
    } finally {
      setBusy(false)
    }
  }, [])

  const onDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files && e.dataTransfer.files[0]
    run(f)
  }

  const download = () => {
    if (!res) return
    const a = document.createElement('a')
    a.href = res.annotated
    a.download = (fileName || 'detection').replace(/\.[^.]+$/, '') + '_pred.jpg'
    a.click()
  }

  const copyJson = async () => {
    if (!res) return
    try {
      await navigator.clipboard.writeText(JSON.stringify({
        file: fileName, width: res.width, height: res.height, detections: res.detections,
      }, null, 2))
      setCopied('已复制')
      setTimeout(() => setCopied(''), 1500)
    } catch {
      setCopied('复制失败')
    }
  }

  const counts = res ? countByLabel(res.detections) : {}
  const avg = res && res.detections.length
    ? res.detections.reduce((s, d) => s + d.score, 0) / res.detections.length
    : 0

  return (
    <div className="image-page">
      <div
        className={'dropzone' + (dragOver ? ' over' : '')}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current && inputRef.current.click()}
      >
        <input
          ref={inputRef} type="file" accept="image/*" style={{ display: 'none' }}
          onChange={(e) => { run(e.target.files && e.target.files[0]); e.target.value = '' }}
        />
        <div className="drop-icon">⬆</div>
        <div className="drop-title">把图片拖到这里，或点击选择文件</div>
        <div className="drop-sub">支持 JPG · PNG · WEBP，单张检测</div>
        {busy && <div className="drop-busy">推理中…</div>}
      </div>

      {err && <div className="banner err">{err}</div>}

      {res && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">检出目标</div>
              <div className="kpi-value">{res.detections.length}</div>
              <div className="kpi-sub">{res.width}×{res.height}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">平均置信度</div>
              <div className="kpi-value">{avg ? avg.toFixed(2) : '—'}</div>
              <div className="kpi-sub">最高 {res.detections.length ? Math.max(...res.detections.map((d) => d.score)).toFixed(2) : '—'}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">耗时</div>
              <div className="kpi-value">{res.elapsed_ms} ms</div>
              <div className="kpi-sub">预处理+推理+后处理</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">类别</div>
              <div className="kpi-chips">
                {Object.entries(counts).map(([k, v]) => (
                  <span key={k} className="chip" style={{ background: colorOf(k) }}>{k} × {v}</span>
                ))}
                {Object.keys(counts).length === 0 && <span className="muted">无</span>}
              </div>
              <div className="kpi-sub">{fileName}</div>
            </div>
          </div>

          <div className="result">
            <div className="card result-img">
              <div className="card-head">
                <span>带框图</span>
                <span className="muted">{fileName}</span>
              </div>
              <img src={res.annotated} alt="annotated" />
              <div className="btnrow" style={{ marginTop: 12 }}>
                <button className="btn primary" onClick={download}>下载标注图</button>
                <button className="btn" onClick={copyJson}>复制 JSON</button>
                <span className="okmsg">{copied}</span>
                <button className="btn" onClick={() => inputRef.current && inputRef.current.click()}>换一张</button>
              </div>
            </div>

            <div className="card result-list">
              <div className="card-head">
                <span>检测框列表</span>
                <span className="muted">共 {res.detections.length} 个</span>
              </div>
              {res.detections.length === 0 ? (
                <div className="empty">没有检测到目标</div>
              ) : (
                <table className="tbl">
                  <thead>
                    <tr><th>#</th><th>类别</th><th>置信度</th><th>框 x1,y1,x2,y2</th></tr>
                  </thead>
                  <tbody>
                    {res.detections.map((d, i) => (
                      <tr key={i}>
                        <td>{i + 1}</td>
                        <td>
                          <span className="dot" style={{ background: colorOf(d.label) }} />{d.label}
                        </td>
                        <td>
                          <span className="scorebar"><span style={{ width: (d.score * 100) + '%', background: colorOf(d.label) }} /></span>
                          <span className="scoretext">{d.score.toFixed(2)}</span>
                        </td>
                        <td className="mono">{d.box.map((v) => Math.round(v)).join(', ')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
