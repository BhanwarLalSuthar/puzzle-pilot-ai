import { useState, type CSSProperties } from 'react'
import { ArrowLeft, Check, ChevronDown, CircleAlert, Crosshair, Info, Trophy } from 'lucide-react'
import { Queen } from './Board'
import type { Game } from './game'
import { coordinate, ms, percent, solvers, type Frame, type Mode, type Trace } from './playback'

export function Solver({ mode, other, change, label = 'Solver' }: {
  mode: Mode; other?: Mode; change: (mode: Mode) => void; label?: string
}) {
  return <label className="picker">
    <select aria-label={label} value={mode} onChange={e => change(e.target.value as Mode)}>
      {(Object.keys(solvers) as Mode[]).map(m =>
        <option key={m} value={m} disabled={other === m}>{solvers[m][0]}</option>)}
    </select><ChevronDown />
  </label>
}

export function Position({ game, frame, path, overlay }: {
  game: Game; frame?: Frame; path: number[]; overlay: boolean
}) {
  const { size, regions } = game
  const move = frame?.kind === 'place' ? frame : undefined
  const ranking = overlay ? move?.ranking : undefined
  const [inspect, setInspect] = useState<number>()
  return <div className="board position" role="group" aria-label="Recorded position"
    style={{ '--size': size } as CSSProperties}>
    {regions.map((row, r) => row.map((region, c) => {
      const a = r * size + c
      const queen = game.queens[r][c] || path.includes(a)
      const selected = a === move?.action
      const rank = ranking?.findIndex(item => item.action === a) ?? -1
      const p = ranking?.[rank]?.probability
      const label = coordinate(a, size) + (queen ? ', queen' : '') +
        (selected ? ', selected' : '') + (p === undefined ? '' : ', ' + percent(p))
      const edges = { 'data-region': region, 'data-right': c+1 < size && region !== row[c+1],
        'data-bottom': r+1 < size && regions[r+1][c] !== region }
      if (p === undefined) return <div className="cell" key={a} {...edges} role="img" aria-label={label}
        data-selected={selected} data-removed={frame?.kind === 'backtrack' && frame.removed === a}>
        {queen ? <Queen /> : selected ? <Crosshair /> : frame?.kind === 'backtrack' && frame.removed === a ? <ArrowLeft /> : null}
      </div>
      return <button className="cell" key={a} {...edges} aria-label={label} data-selected={selected}
        onMouseEnter={() => setInspect(a)} onMouseLeave={() => setInspect(undefined)}
        onFocus={() => setInspect(a)} onBlur={() => setInspect(undefined)}
        onClick={() => setInspect(a)}>
        {inspect === a ? <strong>{percent(p)}</strong> :
          rank < 3 ? <b className="rank">{rank + 1}</b> :
          <span className="mass" style={{ opacity: .16 + .84 * Math.sqrt(p),
            width: (8 + 52 * Math.sqrt(p)) + '%' }} />}
      </button>
    }))}
  </div>
}

export function Metrics({ trace }: { trace: Trace }) {
  return <dl className="metrics">
    <div><dt>Neural decisions</dt><dd>{trace.evaluations}</dd></div>
    <div><dt>Inference</dt><dd>{ms(trace.inference_ms)}</dd></div>
    <div><dt>Planning</dt><dd>{ms(trace.search?.planning_ms)}</dd></div>
    <div><dt>Backtracks</dt><dd>{trace.search?.backtracks ?? '—'}</dd></div>
    <div><dt>Total processing</dt><dd>{ms(trace.total_ms)}</dd></div>
  </dl>
}

export function Outcome({ trace, status, change }: { trace: Trace; status: string; change: () => void }) {
  return <div className="outcome">
    <h2>{trace.status === 'SOLVED' ? <Trophy /> : <CircleAlert />}{status}</h2>
    <p>{solvers[trace.mode][0]} · {trace.actions.length} placements</p>
    {trace.status === 'DEAD_END' && <p>No legal moves remain. Step back to inspect the path.</p>}
    {trace.search?.budget && <p>Search reached the {trace.search.budget} limit before verifying a solution.</p>}
    <Metrics trace={trace} />
    <p>Processing excludes playback. Search time includes inference.</p>
    <button className="outline" onClick={change}>Try another solver</button>
  </div>
}

export function Decision({ frame, size, step, explore }: {
  frame: Frame; size: number; step: number; explore: boolean
}) {
  if (frame.kind !== 'place') return <section className="event">
    <h2>{frame.kind === 'reject' ? 'Failed branch' : 'Backtrack'}</h2>
    <p>{frame.removed !== undefined ? 'Removed the queen at ' + coordinate(frame.removed, size) + '.' :
      'The forward check found no feasible continuation.'}</p>
  </section>
  const { action, ranking, candidates } = frame
  const selected = ranking.find(c => c.action === action)
  const row = Math.floor(action / size)
  return <>
    <div className="decision-heading"><h2>{explore ? 'Event' : 'Decision'} {step}</h2>
      {selected && <span>{ranking.length} legal {ranking.length === 1 ? 'move' : 'moves'}</span>}
    </div>
    <div className="selection"><Crosshair /><div><small>{explore ? 'Search proposal' : 'Selected move'}</small>
      <strong>{coordinate(action, size)}</strong></div>
      {selected && <b>{percent(selected.probability)}</b>}
    </div>
    {candidates.length > 0 && <p>MRV row {row+1} · {candidates.length} {candidates.length === 1 ? 'candidate' : 'candidates'}
      {!selected && ' in column order'}</p>}
    {selected ? <>
      <h3>Top candidates</h3>
      <ol className="ranking">{ranking.slice(0, 3).map(({ action: a, probability }, i) =>
        <li key={a} data-choice={a === action}>
          <span>{i+1}</span>
          <div>{coordinate(a, size)}{a === action && <Check aria-label="Selected" />}
            <div className="bar"><div style={{ width: 100 * probability + '%' }} /></div>
          </div>
          <b>{percent(probability)}</b>
        </li>)}</ol>
      <div className="timing"><span>Inference <b>{ms(frame.inference_ms)}</b></span>
        <span>Entropy <b>{frame.entropy?.toFixed(2)} nats</b></span></div>
      <p className="note"><Info />Move probabilities describe the policy’s choices. They don’t measure correctness.</p>
    </> : <p>Available columns · {candidates.map(a => a % size + 1).join(', ')}</p>}
  </>
}

export function SearchStats({ trace, expanded }: { trace: Trace; expanded?: number }) {
  const s = trace.search
  if (!s) return null
  return <div className="search-stats">
    <h3>Search totals</h3>
    {expanded != null && <p>{expanded} states expanded so far</p>}
    <p>{s.expanded} expanded · {s.generated} generated · {s.pruned} pruned</p>
    <p>{s.backtracks} backtracks · {trace.evaluations} neural evaluations</p>
    <p>{ms(s.planning_ms)} · {s.budget ? 'Limit reached (' + s.budget + ')' : 'Within budget'}</p>
  </div>
}
