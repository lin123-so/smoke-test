import { useEffect, useState } from 'react'
import Overview from './Overview.jsx'
import ImageDetect from './ImageDetect.jsx'
import CameraDetect from './CameraDetect.jsx'
import Records from './Records.jsx'
import Settings from './Settings.jsx'

function Icon({ name }) {
  const p = {
    width: 17, height: 17, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor',
    strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round',
  }
  switch (name) {
    case 'grid':
      return (
        <svg {...p}>
          <rect x="3" y="3" width="7" height="7" rx="1.5" />
          <rect x="14" y="3" width="7" height="7" rx="1.5" />
          <rect x="3" y="14" width="7" height="7" rx="1.5" />
          <rect x="14" y="14" width="7" height="7" rx="1.5" />
        </svg>
      )
    case 'image':
      return (
        <svg {...p}>
          <rect x="3" y="4" width="18" height="16" rx="2.5" />
          <circle cx="8.5" cy="9.5" r="1.6" />
          <path d="M21 16l-5-5-8 8" />
        </svg>
      )
    case 'camera':
      return (
        <svg {...p}>
          <rect x="2.5" y="6" width="13" height="12" rx="2.5" />
          <path d="M15.5 10.5L21.5 7v10l-6-3.5" />
        </svg>
      )
    case 'records':
      return (
        <svg {...p}>
          <path d="M4 6h16M4 12h16M4 18h10" />
        </svg>
      )
    case 'settings':
      return (
        <svg {...p}>
          <path d="M4 7h10M18 7h2M4 12h2M10 12h10M4 17h8M16 17h4" />
          <circle cx="16" cy="7" r="2" />
          <circle cx="8" cy="12" r="2" />
          <circle cx="14" cy="17" r="2" />
        </svg>
      )
    default:
      return null
  }
}

const NAV = [
  { key: 'overview', label: '总览', icon: 'grid' },
  { key: 'image', label: '图片检测', icon: 'image' },
  { key: 'camera', label: '摄像头检测', icon: 'camera' },
  { key: 'records', label: '检测记录', icon: 'records' },
  { key: 'settings', label: '系统设置', icon: 'settings' },
]

const TITLES = {
  overview: '总览',
  image: '图片检测',
  camera: '摄像头检测',
  records: '检测记录',
  settings: '系统设置',
}

function pageFromHash() {
  const k = (window.location.hash || '').replace(/^#\/?/, '')
  return TITLES[k] ? k : 'overview'
}

export default function App() {
  const [page, setPage] = useState(pageFromHash)
  const [health, setHealth] = useState(null)
  const [clock, setClock] = useState(() => new Date())

  useEffect(() => {
    const onHash = () => setPage(pageFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const goto = (k) => {
    setPage(k)
    if (window.location.hash !== '#/' + k) window.location.hash = '#/' + k
  }

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((j) => { if (j.ok) setHealth(j) })
      .catch(() => {})
  }, [])

  useEffect(() => {
    const t = setInterval(() => setClock(new Date()), 1000)
    return () => clearInterval(t)
  }, [])

  const hh = String(clock.getHours()).padStart(2, '0')
  const mm = String(clock.getMinutes()).padStart(2, '0')
  const ss = String(clock.getSeconds()).padStart(2, '0')
  const dateStr = `${clock.getFullYear()}-${String(clock.getMonth() + 1).padStart(2, '0')}-${String(clock.getDate()).padStart(2, '0')}`

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">◉</div>
          <div className="brand-name">香烟检测</div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <button
              key={n.key}
              className={'nav-item' + (page === n.key ? ' active' : '')}
              onClick={() => goto(n.key)}
            >
              <Icon name={n.icon} />
              <span>{n.label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className={'status-dot' + (health ? ' on' : '')} />
          <span>{health ? '运行中' : '未连接'}</span>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="page-title">{TITLES[page]}</div>
          <div className="topbar-right">
            <span className="clock">{dateStr} {hh}:{mm}:{ss}</span>
          </div>
        </header>
        <div className="content">
          {page === 'overview' && <Overview onGoto={goto} />}
          {page === 'image' && <ImageDetect />}
          {page === 'camera' && <CameraDetect />}
          {page === 'records' && <Records />}
          {page === 'settings' && <Settings health={health} onHealth={setHealth} />}
        </div>
      </main>
    </div>
  )
}
