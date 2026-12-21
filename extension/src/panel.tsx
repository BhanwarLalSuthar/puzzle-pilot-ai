import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  CircleCheck,
  Crown,
  Hand,
  Pause,
  Play,
  RotateCcw,
  ScanLine,
  Settings2,
  Square,
} from 'lucide-react'
import '@fontsource-variable/dm-sans'
import './style.css'
import {
  active,
  modes,
  ports,
  speeds,
  type Mode,
  type Options,
  type Position,
  type Port,
} from './core'
import { Agent, initial } from './agent'
import { capabilities } from './api'
import { current } from './adapter'

function Preview({ board, target }: { board: Position; target?: number }) {
  return (
    <div
      className="preview"
      aria-label="Recognized position"
      style={{ gridTemplateColumns: 'repeat(' + board.size + ',1fr)' }}
    >
      {board.regions.flat().map((color, i) => (
        <span
          key={i}
          className={target === i ? 'next' : ''}
          style={{
            background: [
              '#c9bafa',
              '#ffcd9f',
              '#a7dfcb',
              '#a9cff6',
              '#f6b8c8',
              '#f6e391',
              '#c5e39a',
              '#eca78e',
            ][color],
          }}
        >
          {board.queens.includes(i) ? <Crown /> : board.notes.includes(i) ? '×' : ''}
        </span>
      ))}
    </div>
  )
}

function Panel() {
  const [report, setReport] = useState(initial)
  const [available, setAvailable] = useState<Mode[]>([])
  const [connection, setConnection] = useState('Checking…')
  const [page, setPage] = useState(false)
  const [settings, showSettings] = useState(false)
  const [details, showDetails] = useState(false)
  const [theme, setTheme] = useState(localStorage.theme || 'Auto')
  const [port, setPort] = useState<Port>(ports.find((p) => String(p) === localStorage.port) ?? 8000)
  const [mode, setMode] = useState<Mode>('classical')
  const [speed, setSpeed] = useState<Options['speed']>('Normal')
  const [agent] = useState(
    () =>
      new Agent(setReport, (list) => {
        setAvailable(list)
        setConnection(list.length ? 'Connected' : 'Offline')
      }),
  )
  const { state, message, metrics, board, target, probability } = report
  const running = active(state)
  const paused = state === 'PAUSED'
  const ready = available.includes(mode)
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.theme = theme
  }, [theme])
  useEffect(() => {
    if (running) return
    const controller = new AbortController()
    localStorage.port = port
    const check = () =>
      capabilities(port, controller.signal)
        .then((list) => {
          if (!controller.signal.aborted) {
            setAvailable(list)
            setConnection('Connected')
          }
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            setAvailable([])
            setConnection('Offline')
          }
        })
    void check()
    const timer = setInterval(check, 6000)
    return () => {
      controller.abort()
      clearInterval(timer)
    }
  }, [port, running])
  useEffect(() => {
    const check = () =>
      current().then(
        () => setPage(true),
        () => setPage(false),
      )
    void check()
    chrome.tabs.onActivated.addListener(check)
    chrome.tabs.onUpdated.addListener(check)
    const stop = () => agent.cancel('STOPPED')
    const hide = () => {
      if (document.hidden) stop()
    }
    window.addEventListener('pagehide', stop)
    document.addEventListener('visibilitychange', hide)
    return () => {
      stop()
      chrome.tabs.onActivated.removeListener(check)
      chrome.tabs.onUpdated.removeListener(check)
      window.removeEventListener('pagehide', stop)
      document.removeEventListener('visibilitychange', hide)
    }
  }, [agent])
  const start = (resume = false) => void agent.start({ mode, port, speed }, resume)
  const inference = metrics.inference.at(-1)
  return (
    <main data-state={state} data-report={JSON.stringify(report)}>
      <header>
        <img width="26" src="pilot.svg" alt="" />
        <strong>PuzzlePilot</strong>
        <small className={available.length ? 'online' : ''}>● {connection}</small>
        <button
          className="icon"
          aria-label="Settings"
          aria-expanded={settings}
          onClick={() => showSettings(!settings)}
        >
          <Settings2 />
        </button>
      </header>
      {settings && (
        <section className="settings">
          <label>
            Local API port
            <select
              disabled={running}
              value={port}
              onChange={(e) => setPort(Number(e.target.value) as Port)}
            >
              {ports.map((p) => (
                <option key={p}>{p}</option>
              ))}
            </select>
          </label>
          <label>
            Theme
            <select value={theme} onChange={(e) => setTheme(e.target.value)}>
              {['Auto', 'Light', 'Dark'].map((t) => (
                <option key={t}>{t}</option>
              ))}
            </select>
          </label>
        </section>
      )}
      <div className="site">
        {page ? <CircleCheck /> : <ScanLine />}
        {page ? 'Local Play' : 'Open local Play and click the toolbar icon'}
      </div>
      <section className="display">
        <div className="line">
          <b>{board ? board.size + ' × ' + board.size : 'Regional Queens'}</b>
          <span>
            <Crown />
            {board ? board.queens.length + ' / ' + board.size : '—'}
          </span>
        </div>
        <progress
          aria-label="Queens placed"
          value={board?.queens.length ?? 0}
          max={board?.size ?? 1}
        />
        <div className="line summary">
          {board ? (
            <Preview board={board} target={target} />
          ) : (
            <div className="scan">
              <ScanLine />
            </div>
          )}
          <div role="status">
            <b>{state.replaceAll('_', ' ').toLowerCase()}</b>
            <p>{message}</p>
            {inference !== undefined && <small>Inference {inference.toFixed(1)} ms</small>}
          </div>
        </div>
      </section>
      <label>
        Solver
        <select value={mode} disabled={running} onChange={(e) => setMode(e.target.value as Mode)}>
          {(Object.keys(modes) as Mode[]).map((key) => (
            <option key={key} value={key} disabled={!available.includes(key)}>
              {modes[key]}
              {available.length && !available.includes(key) ? ' · unavailable' : ''}
            </option>
          ))}
        </select>
      </label>
      <fieldset disabled={running}>
        <legend>Execution speed</legend>
        <div className="speeds">
          {(Object.keys(speeds) as Options['speed'][]).map((s) => (
            <button key={s} aria-pressed={speed === s} onClick={() => setSpeed(s)}>
              {s}
            </button>
          ))}
        </div>
      </fieldset>
      <div className="controls">
        {running ? (
          <button className="primary" onClick={() => agent.cancel('PAUSED')}>
            <Pause />
            Pause
          </button>
        ) : (
          <button className="primary" disabled={!ready || !page} onClick={() => start(paused)}>
            <Play />
            {paused ? 'Resume' : 'Start Agent'}
          </button>
        )}
        {(running || paused) && (
          <button onClick={() => agent.cancel('STOPPED')}>
            <Square />
            Stop
          </button>
        )}
      </div>
      {(running || paused) && (
        <button className="wide" onClick={() => agent.cancel('USER_CONTROL')}>
          <Hand />
          Take Over
        </button>
      )}
      {!running && state !== 'IDLE' && (
        <button className="wide" disabled={!ready || !page} onClick={() => start()}>
          <RotateCcw />
          Restart analysis
        </button>
      )}
      <label className="details">
        <input type="checkbox" checked={details} onChange={(e) => showDetails(e.target.checked)} />
        Prediction details
      </label>
      {details && (
        <p>
          {modes[mode]} · {metrics.verified} moves verified
          <br />
          {probability !== undefined
            ? 'Selected action probability ' + (100 * probability).toFixed(1) + '%'
            : 'No current policy probability'}
          {metrics.recognition.length > 0 && (
            <>
              <br />
              Recognition {metrics.recognition.at(-1)!.toFixed(1)} ms
            </>
          )}
        </p>
      )}
      <footer>
        {connection === 'Offline'
          ? 'Start the local API with vision enabled and check the port in Settings.'
          : 'Visible tab images stay on this device. Keep the full board in view.'}
      </footer>
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<Panel />)
