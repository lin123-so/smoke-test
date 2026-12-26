import { useCallback, useEffect, useState } from 'react'

const COLORS = { cig_butt: '#f59e0b', smoking: '#fb7185' }
const colorOf = (l) => COLORS[l] || '#22c55e'

const FILTERS = [
  { key: 'all', label: '全部' },
  { key: 'cig_butt', label: 'cig_butt' },
  { key: 'smoking', label: 'smoking' },
]

export default function Records() {
  const [list, setList] = useState([])
  const [filter, setFilter] = useState('all')
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(false)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const q = filter === 'all' ? '' : '?label=' + encodeURIComponent(filter)
      const r = await fetch('/api/records' + q)
      const j = await r.json()
      if (!j.ok) throw new Error(j.error || 'load failed')
      setList(j.records || [])
      setErr('')
    } catch (e) {
      setErr(String(e.message || e))
    } finally {
      setLoading(false)
    }
  }, [filter])

  useEffect(() => { load() }, [load])

  const clearAll = async () => {
    if (!window.confirm('确定清空所有检测记录？')) return
    try {
      await fetch('/api/records/clear', { method: 'POST' })
      load()
    } catch (e) {
      setErr(String(e))
    }
  }

  return (
    <div className="records-page">
      <div className="rec-toolbar">
        <div className="rec-filters">
          {FILTERS.map((f) => (
            <button
              key={f.key}
              className={'chip-btn' + (filter === f.key ? ' active' : '')}
              onClick={() => setFilter(f.key)}
            >
              {f.label}
            </button>
          ))}
          <span className="muted" style={{ marginLeft: 8 }}>{loading ? '加载中…' : '共 ' + list.length + ' 条'}</span>
        </div>
        <button className="btn" onClick={clearAll}>清空记录</button>
      </div>

      {err && <div className="banner err">{err}</div>}

      {list.length === 0 ? (
        <div className="empty big">
          还没有检测记录<br />
          去「图片检测」上传一张图，或去「摄像头检测」开一下摄像头
        </div>
      ) : (
        <div className="rec-grid">
          {list.map((r) => (
            <div className="rec-card" key={r.id}>
              <img src={r.image} alt={r.label} loading="lazy" />
              <div className="rec-info">
                <div className="rec-line1">
                  <span className="chip" style={{ background: colorOf(r.label) }}>{r.label}</span>
                  <span className="rec-score">{r.score.toFixed(2)}</span>
                  <span className="rec-src">{r.source === 'camera' ? '摄像头' : '图片'}</span>
                </div>
                <div className="rec-time muted">{r.time}</div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
