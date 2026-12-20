import { useEffect, useRef, useState, type ReactNode } from 'react'
import {
  ChevronDown, CircleHelp, Clock3, Lightbulb, Moon, PencilLine, Plus,
  Redo2, RotateCcw, Sun, Undo2, X, CircleAlert, LoaderCircle, Trophy,
} from 'lucide-react'
import { Board, Queen } from './Board'
import { Lab } from './AILab'
import { ApiError, requestGame, useClock, type Game } from './game'

function Rules() {
  return <ul className="rules">
    {['One queen per row and column.', 'One queen per colored region.', 'Queens can’t touch, even diagonally.']
      .map((text, i) => <li key={text}>
        <span className={`diagram rule-${i}`} aria-hidden="true">
          {Array.from({ length: 9 }, (_, cell) => <span key={cell}>
            {cell === 4 ? <Queen /> : i === 2 && <X />}
          </span>)}
        </span>{text}
      </li>)}
  </ul>
}

function Modal({ close, children }: { close: () => void, children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current!
    el.showModal()
    return () => el.close()
  }, [])
  return <dialog ref={ref} aria-labelledby="dialog-title" onCancel={close}>
    <button className="icon close" onClick={close} aria-label="Close"><X /></button>
    {children}
  </dialog>
}

function initialDark() {
  try { return localStorage.getItem('theme') === 'dark' } catch { return false }
}

export default function App() {
  const [lab, setLab] = useState(location.hash === '#lab')
  useEffect(() => {
    const navigate = () => setLab(location.hash === '#lab')
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  const [dark, setDark] = useState(initialDark)
  const [game, setGame] = useState<Game>()
  const [pendingSize, setPendingSize] = useState<number>()
  const [notes, setNotes] = useState(new Set<number>())
  const [mark, setMark] = useState(false)
  const [modal, show] = useState<'help' | 'win' | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const lock = useRef(false)
  const clock = useClock()
  const count = game?.queens.flat().filter(Boolean).length ?? 0
  const size = pendingSize ?? game?.size ?? 6
  const dead = game?.status === 'DEAD_END'
  const solved = game?.status === 'SOLVED'
  const loading = pendingSize !== undefined
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
    try { localStorage.setItem('theme', dark ? 'dark' : 'light') } catch { /* Private browsing */ }
  }, [dark])

  useEffect(() => {
    if (lab || game) return
    const params = new URLSearchParams(location.search)
    const n = Number(params.get('size'))
    const seed = params.get('seed')
    void start([4,5,6,7,8].includes(n) ? n : 6,
      seed && /^\d+$/.test(seed) && Number.isSafeInteger(+seed) ? +seed : undefined)
  }, [lab, game])

  // Serialize requests, including creation. Never retry a toggle on a lost response.
  async function send(path: string, body: object, fresh = false) {
    if (lock.current) return
    lock.current = true
    setBusy(true)
    setError('')
    const at = performance.now()
    try {
      let next: Game
      try {
        next = await requestGame(path, body)
        if (!fresh && game && (next.id !== game.id || next.revision !== game.revision + 1)) {
          throw new ApiError(502, 'The local API returned an unexpected board revision.')
        }
      } catch (err) {
        // A commit may survive a lost or malformed acknowledgment. Read once
        // to reconcile the position while leaving the original toggle alone.
        if (!game || fresh || (err instanceof ApiError && err.status < 500 && err.status !== 409)) throw err
        next = await requestGame('/' + game.id)
        if (next.id !== game.id || next.revision < game.revision) throw err
        setError('Board refreshed. Check your position and try again.')
      }
      setGame(next)
      if (!fresh && next.revision === game?.revision) return
      if (fresh || next.moves === 0) {
        clock.reset()
        setNotes(new Set())
        setMark(false)
      } else if (next.status === 'SOLVED') {
        clock.stop(at)
        show('win')
      } else {
        clock.run(at)
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Can’t reach PuzzlePilot. Check the local server and retry.')
    } finally {
      lock.current = false
      setBusy(false)
      setPendingSize(undefined)
    }
  }

  function start(n: number, seed?: number) {
    if (lock.current) return
    show(null)
    setPendingSize(n)
    return send('', { size: n, seed }, true)
  }
  function change(action: string, data = {}) {
    if (game) void send(`/${game.id}/${action}`, { revision: game.revision, ...data })
  }
  function play(row: number, col: number) {
    if (!game || lock.current) return
    if (mark && !game.queens[row][col]) {
      const index = row * size + col
      const updated = new Set(notes)
      if (updated.has(index)) updated.delete(index)
      else updated.add(index)
      setNotes(updated)
      if (!solved) clock.run(performance.now())
      setError('')
    } else change('actions', { row, col })
  }
  const message = loading ? 'Preparing your puzzle…' : error || (
    solved ? 'Puzzle completed. Every queen is in place!' :
    dead ? 'No moves left. Undo or remove a queen.' :
    mark ? 'Select an empty square to add or erase a mark.' :
    count ? 'Select a queen to remove it.' : 'Select a square to place your first queen.'
  )
  const themeLabel = `Switch to ${dark ? 'light' : 'dark'} theme`
  return <>
    <header><div className="wrap">
      <div className="brand"><img src="/pilot.svg" alt="" />PuzzlePilot</div>
      <nav aria-label="Main">
        <a href="#play" aria-current={!lab ? 'page' : undefined}>Play</a>
        <a href="#lab" aria-current={lab ? 'page' : undefined}>AI Lab</a>
      </nav>
      {!lab && <button className="help" aria-label="How to play" onClick={() => show('help')}><CircleHelp /><span>How to play</span></button>}
      <button className="icon theme" aria-label={themeLabel} title={themeLabel}
        onClick={() => setDark(!dark)}>{dark ? <Sun /> : <Moon />}</button>
    </div></header>
    {lab ? <Lab /> : <main className="wrap">
      <div className="heading">
        <h1>Regional Queens<svg aria-hidden="true" viewBox="0 0 42 42">
          <path d="M16 5Q17 20 31 21Q17 22 16 38Q14 22 1 21Q14 20 16 5M33 0Q34 8 41 9Q34 10 33 18Q32 10 25 9Q32 8 33 0" />
        </svg></h1>
        <label className="size">
          <select data-testid="size-selector" aria-label="Puzzle size" disabled={busy}
            value={size} onChange={e => start(+e.target.value)}>
            {[4,5,6,7,8].map(n => <option key={n} value={n}>{n} × {n}</option>)}
          </select><ChevronDown />
        </label>
        <button className="primary" data-testid="new-puzzle" onClick={() => start(size)}
          disabled={busy}>{loading ? <LoaderCircle className="spin" /> : <Plus />}New puzzle</button>
      </div>
      <div className="layout">
        <section className="play">
          {game ? <Board key={game.id} game={game} notes={notes} play={play} busy={busy} />
            : <div className="placeholder">{loading ? <LoaderCircle className="spin" /> :
              <button className="primary" onClick={() => start(size)}>Retry</button>}</div>}
          <div className={`message ${error || dead ? 'alert' : ''}`} role="status"
            data-testid="board-status" data-status={game?.status}>
            {error || dead ? <CircleAlert /> : solved ? <Trophy /> : <Lightbulb />}{message}
          </div>
        </section>
        <div className="panel">
          <div className="stats">
            <div><span><Clock3 />Time</span><strong data-testid="timer">{clock.time}</strong></div>
            <div><span><Queen />Queens</span>
              <strong data-testid="queen-count" aria-live="polite" aria-atomic="true">
                {count} <small>of</small> {game?.size ?? size}
              </strong>
            </div>
          </div>
          <div className="tools" role="group" aria-label="Placement tool">
            <button aria-pressed={!mark} onClick={() => { setMark(false); setError('') }}><Queen />Queen</button>
            <button aria-pressed={mark} onClick={() => { setMark(true); setError('') }}><PencilLine />Mark</button>
          </div>
          <div className="actions">
            {([['undo', Undo2, game?.can_undo], ['redo', Redo2, game?.can_redo],
              ['reset', RotateCcw, game && (game.moves > 0 || notes.size > 0)]] as const)
              .map(([name, Icon, enabled]) => <button key={name} data-testid={name}
                disabled={busy || !enabled} onClick={() => change(name)}><Icon />{name}</button>)}
          </div>
        </div>
        <aside><h2>Quick rules</h2><Rules /></aside>
      </div>
    </main>}
    {!lab && modal === 'help' && <Modal close={() => show(null)}>
      <h2 id="dialog-title">How to play</h2>
      <Rules />
      <p>Distant diagonals are allowed. Each outlined area is one region.</p>
      <p>Tap to place or remove a queen. Use Mark for private notes. Tap a mark again to erase it. Undo and Redo apply to queens only.</p>
      <p>Use arrow keys to move, then Enter or Space to play. Reset clears the board, notes and timer.</p>
      <button className="primary" onClick={() => show(null)}>Got it</button>
    </Modal>}
    {!lab && modal === 'win' && game && <Modal close={() => show(null)}>
      <div className="win">
        <Trophy />
        <h2 id="dialog-title">Puzzle completed</h2>
        <p>{size} × {size} Regional Queens</p>
        <div className="summary">
          <div>{clock.time}<span>Time</span></div>
          <div>{game.moves}<span>Moves</span></div>
          <div>{game.undos}<span>Undos</span></div>
        </div>
        <button className="primary" onClick={() => start(size)}>Play another puzzle</button>
      </div>
    </Modal>}
  </>
}
