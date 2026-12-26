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
  checking, readiness, sameDocument,
  type Capture, type Page,
  modes,
  speeds,
  type Mode,
  type Options,
  type Position,
} from './core'
import { Agent, initial } from './agent'
import { actor } from './native/runtime'
import { Mounting, playDocument } from './adapter'

function Preview({ board, target }: { board: Position; target?: number }) {
  return (
    <div
      className="preview"
      role="img"
      aria-label={'Last recognized board, ' + board.queens.length + ' of ' + board.size + ' queens'}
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
  const [service, setService] = useState(checking)
  const [attempt, retry] = useState(0)
  const [page, setPage] = useState<Page>()
  const [grants, setGrants] = useState<Record<string, Capture>>({})
  const [settings, showSettings] = useState(false)
  const [details, showDetails] = useState(false)
  const [theme, setTheme] = useState(localStorage.theme || 'Auto')
  const [mode, setMode] = useState<Mode>('classical')
  const [speed, setSpeed] = useState<Options['speed']>('Normal')
  const [agent] = useState(() => new Agent(setReport, setService, (doc, value) => {
    setGrants((old) => old[doc.documentId] === value ? old : { ...old, [doc.documentId]: value })
  }))
  const { state, message, metrics, target, probability } = report
  const capture = (page && grants[page.documentId]) || 'unknown'
  const { ready, running, reason } = readiness(service, page, capture, mode, state)
  const { connection, modes: available } = service
  const paused = state === 'PAUSED'
  const original = !!(page && report.page && sameDocument(page, report.page))
  const board = original ? report.board : undefined
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.theme = theme
  }, [theme])
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    setService(checking)
    agent.runtime.initialize(signal).then(
      (value) => { if (!signal.aborted) setService(value) },
      (error) => {
        if (!signal.aborted) setService({
          connection: 'Offline', vision: 'unavailable', modes: [], issue: String(error),
        })
      },
    )
    return () => controller.abort()
  }, [agent, attempt])
  useEffect(() => {
    let serial = 0
    let timer: number
    function check() {
      const token = ++serial
      clearTimeout(timer)
      playDocument().then(
        (doc) => { if (serial === token) setPage(doc) },
        (error) => {
          if (serial !== token) return
          setPage(undefined)
          // Play can mount after Chrome reports the document complete.
          if (error instanceof Mounting) timer = window.setTimeout(check, 900)
        },
      )
    }
    function updated(_: number, change: { status?: string; url?: string; title?: string }) {
      if (change.status || change.url || change.title) check()
    }
    function activated(msg: { activated?: number; windowId?: number }, sender: chrome.runtime.MessageSender) {
      if (sender.id !== chrome.runtime.id || sender.tab || !msg?.activated) return
      check()
      void playDocument().then((doc) => {
        if (doc.tabId === msg.activated && doc.windowId === msg.windowId)
          setGrants((old) => ({ ...old, [doc.documentId]: 'activated' }))
      }).catch(() => {})
    }
    check()
    chrome.runtime.onMessage.addListener(activated)
    chrome.tabs.onActivated.addListener(check)
    chrome.tabs.onUpdated.addListener(updated)
    const stop = () => {
      agent.cancel('STOPPED')
      agent.runtime.dispose()
    }
    const hide = () => { if (document.hidden) agent.cancel('STOPPED') }
    window.addEventListener('pagehide', stop)
    document.addEventListener('visibilitychange', hide)
    return () => {
      ++serial
      clearTimeout(timer)
      stop()
      chrome.runtime.onMessage.removeListener(activated)
      chrome.tabs.onActivated.removeListener(check)
      chrome.tabs.onUpdated.removeListener(updated)
      window.removeEventListener('pagehide', stop)
      document.removeEventListener('visibilitychange', hide)
    }
  }, [agent])
  const start = (resume = false) => {
    if (ready && page) void agent.start({ mode, speed }, page, resume)
  }
  const restartWorker = () => retry((n) => n + 1)
  const guidance = reason || (paused && !original ? 'Return to the original puzzle or restart analysis.'
    : paused && report.interruption === 'capture' ? 'Activated. Resume to verify capture.'
    : state === 'IDLE' || (!original && !running)
      ? 'Keep the full board visible. Start to scan and place queens.'
      : message)
  const model = actor(mode)
  const status: Partial<Record<typeof state, string>> = {
    LOADING: 'Loading model', CAPTURING: 'Scanning board', RECOGNIZING: 'Scanning board',
    DECIDING: 'Thinking', EXECUTING: 'Playing', USER_CONTROL: 'You have control',
    PAUSED: report.recognitionRejected ? 'Recognition uncertain' : 'Paused',
  }
  const inference = metrics.inference.at(-1)
  return (
    <main data-startup={agent.runtime.startup} data-state={state} data-capture={capture} data-vision={service.vision} data-report={JSON.stringify(report)}>
      <header>
        <img width="26" src="pilot.svg" alt="" />
        <strong>PuzzlePilot</strong>
        <small className={connection === 'Connected' ? 'online' : ''}>● {connection === 'Connected' ? agent.runtime.running ? 'Vision ready' : 'Starts on run' : connection === 'Checking' ? 'Starting…' : 'Vision stopped'}</small>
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
            Theme
            <select value={theme} onChange={(e) => setTheme(e.target.value)}>
              {['Auto', 'Light', 'Dark'].map((t) => (
                <option key={t}>{t}</option>
              ))}
            </select>
          </label>
          <button disabled={running} onClick={restartWorker} aria-label="Check local vision" title="Check local vision">
            <RotateCcw />
          </button>
        </section>
      )}
      <div className="site">
        {page ? <CircleCheck /> : <ScanLine />}
        {page?.demo ? 'Offline demo' : page ? 'Local Play' : 'Play unavailable'}
        <small>Capture {{ verified: 'verified', unknown: 'unverified', activated: 'activated', denied: 'blocked' }[capture]}</small>
      </div>
      <section className={'display' + (reason ? ' warning' : '')}>
        {board && <>
          <div className="line">
            <b>Regional Queens · {board.size} × {board.size}</b>
            <span><Crown />{board.queens.length} / {board.size}</span>
          </div>
          <progress aria-label="Last recognized queens" value={board.queens.length} max={board.size} />
        </>}
        <div className="line summary">
          {board ? <Preview board={board} target={target} /> :
            <div className="scan">{running ? <ScanLine /> : <Crown />}</div>}
          <div role="status">
            <b>{capture === 'denied' ? 'Allow capture' : reason ? 'Check readiness'
              : state === 'IDLE' || (!original && !paused) ? 'Ready to scan'
              : status[state] ?? state.replaceAll('_', ' ').toLowerCase()}</b>
            <p>{guidance}</p>
            {board && !running && !['COMPLETED', 'DEAD_END'].includes(state) &&
              <small>Last scan</small>}
            {service.issue && !running &&
              <button className="retry" onClick={restartWorker}><RotateCcw />Restart vision</button>}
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
      <small>{model ? model + (agent.runtime.ready(model) ? ' · Ready'
        : state === 'LOADING' ? ' · Loading…' : report.failure === 'MODEL' && report.mode === mode
          ? ' · Unavailable' : ' · Loads on demand') : 'Classical search · No model required'}</small>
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
          <button className="primary" disabled={!ready || (paused && !original)} onClick={() => start(paused)}>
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
      {paused && (
        <button className="wide" disabled={!ready} onClick={() => start()}>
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
          {modes[report.mode ?? mode]} · {metrics.verified} moves verified
          <br />
          {probability !== undefined
            ? 'Selected action probability ' + (100 * probability).toFixed(1) + '%'
            : 'No current policy probability'}
          {metrics.recognition.length > 0 && (
            <>
              <br />
              Recognition {metrics.recognition.at(-1)!.toFixed(1)} ms
              {inference !== undefined && ' · Inference ' + inference.toFixed(1) + ' ms'}
            </>
          )}
        </p>
      )}
      <footer>
        {!page?.demo && <><a href="demo.html" target="_blank" rel="noopener">Open offline demo</a><br /></>}
        Processed in Chrome. Images stay in this extension.
      </footer>
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<Panel />)
