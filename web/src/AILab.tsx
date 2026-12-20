import { useEffect, useState, type CSSProperties } from 'react'
import {
  ChevronDown, Columns2, FlaskConical, LoaderCircle, Pause, Play, Plus, RotateCcw,
  StepBack, StepForward,
} from 'lucide-react'
import { Queen } from './Board'
import { Decision, Metrics, Outcome, Position, SearchStats, Solver } from './Decision'
import { ApiError, requestGame, type Game } from './game'
import { demos, phase, position, solvers, track, usePlayer, useRecording, type Mode, type Phase, type Trace } from './playback'
import './lab.css'

function Playback({ player, title }: { player: ReturnType<typeof usePlayer>; title: string }) {
  const { index, length, running, ended, seek, toggle, speed, setSpeed } = player
  return <div className="playback">
    <p className="playback-note">Precomputed playback · {player.duration.toFixed(1)} s at {speed}×</p>
    <label className="timeline">{title}
      <input id="timeline" aria-label="Decision timeline" type="range" min="0" max={length} value={index}
        style={{ '--played': 100 * index / (length || 1) + '%' } as CSSProperties}
        disabled={!length} onChange={e => seek(+e.target.value)} />
      <span>{index} / {length}</span>
    </label>
    <div className="transport">
      <button aria-label="Restart" title="Restart recording" disabled={!length} onClick={() => seek(0)}><RotateCcw /></button>
      <button aria-label="Previous step" title="Previous step" disabled={!index} onClick={() => seek(index-1)}><StepBack /></button>
      <button className="primary" disabled={!length} onClick={toggle}>
        {running ? <Pause /> : <Play />}{running ? 'Pause' : ended ? 'Replay' : index ? 'Resume' : 'Run'}
      </button>
      <button aria-label="Next step" title="Next step" disabled={ended} onClick={() => seek(index+1)}><StepForward /></button>
      <label className="picker">
        <select aria-label="Playback speed" value={speed} onChange={e => setSpeed(+e.target.value)}>
          {[.5,1,2,4].map(s => <option key={s} value={s}>{s}×</option>)}
        </select><ChevronDown />
      </label>
    </div>
  </div>
}

function Overlay({ enabled, toggle }: { enabled: boolean; toggle: () => void }) {
  return <button className="overlay" role="switch" aria-checked={enabled} onClick={toggle}>
    Probability overlay<span />
  </button>
}

function SkipPosition({ disabled }: { disabled: boolean }) {
  return !disabled && <button className="skip-position"
    onClick={() => document.getElementById('timeline')?.focus()}>Skip to playback</button>
}

function Comparison({ game, traces, player, overlay, toggle, initialTab }: {
  game: Game; traces: Trace[]
  player: ReturnType<typeof usePlayer>; overlay: boolean; toggle: () => void; initialTab: number
}) {
  const [tab, setTab] = useState(initialTab)
  return <div className="comparison">
    <div className="compare-head">
      <span>{player.replay ? 'Synchronized replay' : 'Same puzzle'}</span>
      <Overlay enabled={overlay} toggle={toggle} />
    </div>
    <div className="tools tabs">
      {traces.map(({ mode }, i) => <button key={mode} aria-pressed={i === tab}
        onClick={() => setTab(i)}>{solvers[mode][0]}</button>)}
    </div>
    <SkipPosition disabled={!player.length} />
    {traces.map((trace, i) => {
      const { frame, path } = position(trace, false, player.index)
      const step = Math.min(player.index, trace.actions.length)
      return <section key={trace.mode} className="lane" data-active={tab === i}>
        <div className="lane-title">
          <strong>{solvers[trace.mode][0]}</strong>
          <span role="status">{phase(trace, false, player.index, player.running, player.replay)}</span>
        </div>
        <Position key={step} game={game} frame={frame} path={path} overlay={overlay} />
        <div className="lane-count">Step {step} of {trace.actions.length} · {step} {step === 1 ? 'placement' : 'placements'}</div>
        {player.index >= trace.actions.length && trace.search?.budget &&
          <p>Search reached the {trace.search.budget} limit before verifying a solution.</p>}
        <Metrics trace={trace} />
      </section>
    })}
    <Playback player={player} title="Timeline" />
    <p>Totals cover each complete recording. A single puzzle can’t establish which solver performs better overall.</p>
  </div>
}

interface Settings {
  game: Game; modes: Mode[]; seed: number; temperature: number; initialTab: number
  change: (index: number, mode: Mode) => void; retry: () => void
}

function Studio({ game, modes, seed, temperature, change, retry, initialTab }: Settings) {
  const { traces, error } = useRecording(game, modes, seed, temperature)
  const [explore, setExplore] = useState(false)
  const [overlay, setOverlay] = useState(true)
  const [open, setOpen] = useState(true)
  const length = traces ? Math.max(...traces.map(t => track(t, explore).length)) : 0
  const player = usePlayer(length)
  const toggle = () => setOverlay(!overlay)
  const mode = modes[0]
  if (!traces) return <div className="waiting">
    {error ? <><span role="alert">{error}</span>
      <button className="outline" onClick={retry}>Retry</button></> :
      <span role="status"><LoaderCircle className="spin" />Loading recording…</span>}
  </div>
  if (traces.length === 2) return <Comparison {...{ game, traces, player, overlay, toggle, initialTab }} />
  const trace = traces[0]
  const { index, replay, running } = player
  const { frame, path } = position(trace, explore, index)
  const status = phase(trace, explore, index, running, replay)
  return <div className="studio">
    <section className="stage">
      <SkipPosition disabled={!length} />
      <div className="board-meta">
        <span><Queen />{path.length} / {game.size} queens</span>
        {mode !== 'classical' && <Overlay enabled={overlay} toggle={toggle} />}
      </div>
      <Position key={index + String(explore)} game={game} frame={frame} path={path} overlay={overlay} />
      <Playback player={player} title={explore ? 'Events' : 'Timeline'} />
    </section>
    <section className="inspector">
      <div className="solver-head"><h3>Solver</h3>
        <span role="status" className="state" data-state={status}>{replay && frame ? 'Replay · ' : ''}{status}</span>
      </div>
      <p>{solvers[mode][1]}{mode === 'rl-sampled' && ` Recorded with seed ${seed} at temperature ${temperature}.`}</p>
      {trace.search && <div className="tools views">
        {['Solution playback','Search exploration'].map((name, i) =>
          <button key={name} aria-pressed={explore === !!i} onClick={() => {
            if (explore !== !!i) { player.seek(0); setExplore(!!i) }
          }}>{name}</button>)}
      </div>}
      {explore && <p>Planning only. Attempts can be undone.</p>}
      {frame && <button className="collapse" aria-expanded={open} onClick={() => setOpen(!open)}>Decision inspector <ChevronDown /></button>}
      <div className="details" data-open={open || !frame}>
        {frame ? <Decision frame={frame} step={index+1} size={game.size} explore={explore} /> :
          <Outcome trace={trace} status={status} change={() => change(0,
            mode === 'supervised-greedy' ? 'supervised-hybrid' : 'supervised-greedy')} />}
        <SearchStats trace={trace} expanded={explore ? frame?.expanded : undefined} />
      </div>
    </section>
  </div>
}

export function Lab() {
  const [selection, setSelection] = useState({ demo: 0, size: 6 })
  const [game, setGame] = useState<Game>()
  const [error, setError] = useState('')
  const [state, setState] = useState<Phase>('Idle')
  const [modes, setModes] = useState<Mode[]>(['supervised-greedy'])
  const [initialTab, setInitialTab] = useState(0)
  const [revision, setRevision] = useState(0)
  const [sampling, setSampling] = useState({ seed: 42, temperature: 1 })
  const compare = modes.length === 2
  const { demo, size } = selection
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    setState('Loading')
    requestGame('', { size: selection.size, seed: demos[selection.demo]?.seed }, signal)
      .then(next => {
        if (next.size !== selection.size || next.revision !== 0) {
          throw new ApiError(502, 'The local API returned an unexpected puzzle. Try again.')
        }
        if (!signal.aborted) { setGame(next); setState('Ready') }
      }).catch(err => {
        if (signal.aborted) return
        setState('Error')
        setError(err instanceof ApiError ? err.message : 'Check the local server and retry.')
      })
    return () => controller.abort()
  }, [selection])
  function choose(index: number) {
    setGame(undefined)
    setSelection({ demo: index, size: demos[index]?.size ?? -index })
  }
  function change(i: number, mode: Mode) {
    setInitialTab(i)
    setModes(current => current.map((m, j) => i === j ? mode : m))
  }
  return <main className="lab">
    <div className="lab-heading">
      <h1>AI Lab<FlaskConical /></h1>
      <button className="outline compare-toggle" aria-pressed={compare}
        onClick={() => setModes(current => current.length === 2 ? [current[0]] :
          [current[0], current[0] === 'rl-greedy' ? 'supervised-greedy' : 'rl-greedy'])}>
        <Columns2 />Compare
      </button>
      <label className="picker puzzles">
        <select aria-label="Select puzzle" value={demo} onChange={e => choose(+e.target.value)}>
          <optgroup label="Curated demos">{demos.map((d, i) =>
            <option key={i} value={i}>{d.size} × {d.size} · {d.title}</option>)}</optgroup>
          <optgroup label="Random puzzle">{[4,5,6,7,8].map(n =>
            <option key={n} value={-n}>{n} × {n} · Random</option>)}</optgroup>
        </select><ChevronDown />
      </label>
      <button className="outline new" onClick={() => choose(-size)}><Plus />New puzzle</button>
    </div>
    <div className="identity">{demo >= 0 ? 'Curated demo · Seed ' + demos[demo].seed :
      'Random puzzle · ' + (game?.id.slice(0, 8) ?? '…')} · CPU recording</div>
    <div className="lab-solvers">
      {modes.map((mode, i) => <Solver key={i} mode={mode} other={modes[1-i]}
        change={next => change(i, next)} label={compare ? 'Solver ' + (i + 1) : 'Solver'} />)}
    </div>
    {modes.includes('rl-sampled') && <form className="sampling" onSubmit={e => {
      e.preventDefault()
      const data = new FormData(e.currentTarget)
      setSampling({ seed: Number(data.get('seed')), temperature: Number(data.get('temperature')) })
      setRevision(current => current + 1)
    }}>
      <label>Temperature<input name="temperature" type="number" required min=".1" max="5" step=".1" defaultValue={sampling.temperature} /></label>
      <label>Sampling seed<input name="seed" type="number" required min="0" max={Number.MAX_SAFE_INTEGER} defaultValue={sampling.seed} /></label>
      <button className="outline">Apply</button>
    </form>}
    {state === 'Error' ? <div className="waiting" role="alert">{error}
      <button className="outline" onClick={() => choose(demo)}>Retry</button></div> :
      game ? <Studio key={[game.id, ...modes, revision].join('/')} {...{ game, modes, change, initialTab, ...sampling }}
        retry={() => setRevision(current => current + 1)} /> :
      <div className="waiting" role="status"><LoaderCircle className="spin" />Loading puzzle…</div>}
  </main>
}
