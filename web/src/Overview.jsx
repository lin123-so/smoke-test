import { useCallback, useEffect, useState } from 'react'

const COLORS = { cig_butt: '#f59e0b', smoking: '#fb7185' }
const colorOf = (l) => COLORS[l] || '#22c55e'

function HourBars({ hourly }) {
  const max = Math.max(1, ...hourly)
  return (
    <div className="bars">
      {hourly.map((v, i) => (
        <div key={i} className="bar-col" title={String(i).padStart(2, '0') + ':00 — ' + v + ' 次'}>
          <div className="bar-wrap">
            <div
              className="bar"
              style={{
                height: v ? Math.max(4, (v / max) * 100) + '%' : '0%',
                background: 'linear-gradient(180deg,#22d3ee,#3b82f6)',
              }}
            />
          </div>
          <div className="bar-label">{i % 4 === 0 ? String(i).padStart(2, '0') : ''}</div>
        </div>
      ))}
    </div>
  )
}

function Donut({ dist }) {
  const a = dist?.cig_butt || 0
  const b = dist?.smoking || 0
  const total = a + b
  const R = 52
  const C = 2 * Math.PI * R
  let acc = 0
  const parts = [
    { key: 'cig_butt', value: a, color: COLORS.cig_butt },
    { key: 'smoking', value: b, color: COLORS.smoking },
  ]
  return (
    <div className="donut-wrap">
      <svg width="150" height="150" viewBox="0 0 140 140">
        <circle cx="70" cy="70" r={R} fill="none" stroke="#1e293b" strokeWidth="16" />
        {total > 0 &&
          parts.map((p) => {
            const len = (p.value / total) * C
            const el = (
              <circle
                key={p.key}
                cx="70" cy="70" r={R} fill="none" stroke={p.color} strokeWidth="16"
                strokeDasharray={len + ' ' + (C - len)} strokeDashoffset={-acc}
                transform="rotate(-90 70 70)"
              />
            )
            acc += len
            return el
          })}
        <text x="70" y="68" textAnchor="middle" fill="#e6edf3" fontSize="22" fontWeight="700">{total}</text>
        <text x="70" y="86" textAnchor="middle" fill="#7c8a9c" fontSize="10">次检测</text>
      </svg>
      <div className="donut-legend">
        <div className="legend-row">
          <span className="dot" style={{ background: COLORS.cig_butt }} />
          <span className="legend-name">cig_butt</span>
          <span className="legend-val">{a}{total ? ' · ' + Math.round((a / total) * 100) + '%' : ''}</span>
        </div>
        <div className="legend-row">
          <span className="dot" style={{ background: COLORS.smoking }} />
          <span className="legend-name">smoking</span>
          <span className="legend-val">{b}{total ? ' · ' + Math.round((b / total) * 100) + '%' : ''}</span>
        </div>
      </div>
    </div>
  )
}

export default function Overview({ onGoto }) {
  const [data, setData] = useState(null)
  const [err, setErr] = useState('')

  const load = useCallback(async () => {
    try {
      const r = await fetch('/api/overview')
      const j = await r.json()
      if (!j.ok) throw new Error(j.error || 'load failed')
      setData(j)
      setErr('')
    } catch (e) {
      setErr(String(e.message || e))
    }
  }, [])

  useEffect(() => {
    load()
    const t = setInterval(load, 5000)
    return () => clearInterval(t)
  }, [load])

  if (err) return <div className="banner err">加载总览失败：{err}</div>
  if (!data) return <div className="empty big">加载中…</div>

  const latest = data.recent || []
  const top = latest[0]

  return (
    <div className="overview">
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">今日检测</div>
          <div className="kpi-value">{data.today}</div>
          <div className="kpi-sub">累计 {data.total} 次</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">今日吸烟告警</div>
          <div className="kpi-value" style={{ color: COLORS.smoking }}>{data.smoking_today}</div>
          <div className="kpi-sub">smoking 类</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">平均置信度</div>
          <div className="kpi-value">{data.avg_conf ? data.avg_conf.toFixed(2) : '—'}</div>
          <div className="kpi-sub">所有检出</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">平均延迟</div>
          <div className="kpi-value">{data.avg_latency ? data.avg_latency + ' ms' : '—'}</div>
          <div className="kpi-sub">单帧推理</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head"><span>最近检测</span><span className="muted">{top ? top.time : ''}</span></div>
          {top ? (
            <img className="recent-img" src={top.image} alt="recent detection" />
          ) : (
            <div className="empty">
              还没有检测记录<br />去「图片检测」上传一张，或去「摄像头检测」开摄像头
            </div>
          )}
          <div className="btnrow" style={{ marginTop: 12 }}>
            <button className="btn primary" onClick={() => onGoto('image')}>图片检测</button>
            <button className="btn" onClick={() => onGoto('camera')}>摄像头检测</button>
            <button className="btn" onClick={() => onGoto('records')}>全部记录</button>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><span>最新告警</span><span className="muted">最近 8 条</span></div>
          {latest.length === 0 ? (
            <div className="empty">暂无告警</div>
          ) : (
            <ul className="alarm-list">
              {latest.map((r) => (
                <li key={r.id}>
                  <span className="dot" style={{ background: colorOf(r.label) }} />
                  <span className="alarm-label">{r.label}</span>
                  <span className="alarm-score">{r.score.toFixed(2)}</span>
                  <span className="muted">{r.source === 'camera' ? '摄像头' : '图片'}</span>
                  <span className="muted alarm-time">{r.time.slice(11)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-head"><span>近 24 小时检测趋势</span><span className="muted">按小时</span></div>
          <HourBars hourly={data.hourly} />
        </div>
        <div className="card">
          <div className="card-head"><span>类别分布</span><span className="muted">累计</span></div>
          <Donut dist={data.class_dist} />
        </div>
      </div>
    </div>
  )
}
