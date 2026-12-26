import { useEffect, useState } from 'react'

const COLORS = { cig_butt: '#f59e0b', smoking: '#fb7185' }

function Slider({ label, color, value, min, max, step, onChange, hint }) {
  return (
    <div className="slider-row">
      <div className="slider-label">
        <span className="dot" style={{ background: color }} />
        {label}
      </div>
      <div className="slider-control">
        <input
          type="range" min={min} max={max} step={step} value={value}
          onChange={(e) => onChange(Number(e.target.value))}
        />
        <span className="slider-val">{Number(value).toFixed(2)}</span>
      </div>
      {hint && <div className="slider-hint muted">{hint}</div>}
    </div>
  )
}

export default function Settings({ health, onHealth }) {
  const [conf, setConf] = useState(0.55)
  const [smk, setSmk] = useState(0.35)
  const [iou, setIou] = useState(0.5)
  const [msg, setMsg] = useState('')
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (health) {
      setConf(Number(health.conf ?? 0.55))
      const c1 = health.conf_by_class ? health.conf_by_class['1'] : undefined
      setSmk(Number(c1 != null ? c1 : health.conf ?? 0.35))
      setIou(Number(health.iou ?? 0.5))
    }
  }, [health])

  const save = async () => {
    setSaving(true)
    setMsg('')
    try {
      const r = await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ conf: Number(conf), iou: Number(iou), conf_by_class: { '1': Number(smk) } }),
      })
      const j = await r.json()
      if (!j.ok) throw new Error(j.error || 'save failed')
      if (onHealth) onHealth(j)
      setMsg('已保存 ✓（运行时生效，重启后恢复 configs/default.yaml 里的值）')
      setTimeout(() => setMsg(''), 2500)
    } catch (e) {
      setMsg('保存失败: ' + (e.message || e))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="settings-page">
      <div className="card">
        <div className="card-head"><span>检测阈值</span><span className="muted">运行时生效，不写回 yaml</span></div>

        <Slider
          label="cig_butt 置信度阈值" color={COLORS.cig_butt}
          value={conf} min={0.05} max={0.95} step={0.01} onChange={setConf}
          hint="地上烟头（0 类）的最小置信度"
        />
        <Slider
          label="smoking 置信度阈值" color={COLORS.smoking}
          value={smk} min={0.05} max={0.95} step={0.01} onChange={setSmk}
          hint="手里/嘴里的香烟（1 类）的最小置信度，整体偏低可单独放宽"
        />
        <Slider
          label="IoU (NMS) 阈值" color="#22d3ee"
          value={iou} min={0.05} max={0.95} step={0.01} onChange={setIou}
          hint="重叠框合并阈值，越大保留框越多"
        />

        <div className="btnrow" style={{ marginTop: 14 }}>
          <button className="btn primary" onClick={save} disabled={saving || !health}>
            {saving ? '保存中…' : '保存设置'}
          </button>
          <span className="okmsg">{msg}</span>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><span>运行信息</span><span className="muted">只读</span></div>
        {health ? (
          <table className="tbl info-tbl">
            <tbody>
              <tr><th>模型</th><td className="mono">{health.model_name}</td></tr>
              <tr><th>设备</th><td className="mono">{health.device}{health.cuda === false ? ' (CPU)' : ''}</td></tr>
              <tr><th>输入尺寸</th><td className="mono">{health.imgsz}</td></tr>
              <tr><th>类别</th><td className="mono">0 = cig_butt · 1 = smoking</td></tr>
            </tbody>
          </table>
        ) : (
          <div className="empty">后端未连接</div>
        )}
      </div>
    </div>
  )
}
