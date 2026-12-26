import { useState, type CSSProperties, type KeyboardEvent } from 'react'
import { X } from 'lucide-react'
import type { Game } from './game'

export function Queen() {
  return <svg aria-hidden="true" className="queen" viewBox="0 0 64 64" fill="currentColor">
    <circle cx="32" cy="9" r="5" />
    <circle cx="9" cy="19" r="4.6" />
    <circle cx="55" cy="19" r="4.6" />
    <path d="M8 22q13 7 16 5L32 11l8 16q3 2 16-5L48 43H16Z" />
    <rect x="15" y="45.5" width="34" height="5" rx="2.5" />
    <path d="M15 53h34q2 0 4 4t-3 4H14q-5 0-3-4t4-4Z" />
  </svg>
}

interface Props {
  game: Pick<Game, 'id' | 'size' | 'regions' | 'queens' | 'revision'>
  busy: boolean
  notes: Set<number>
  play: (row: number, col: number) => void
}

export function Board({ game, busy, notes, play }: Props) {
  const { regions, queens, size } = game
  const [focus, setFocus] = useState(0)
  function navigate(event: KeyboardEvent<HTMLButtonElement>, row: number, col: number) {
    if (event.repeat && ['Enter', ' '].includes(event.key)) event.preventDefault()
    const target: Record<string, number> = {
      ArrowUp: Math.max(0, row - 1) * size + col,
      ArrowDown: Math.min(size - 1, row + 1) * size + col,
      ArrowLeft: row * size + Math.max(0, col - 1),
      ArrowRight: row * size + Math.min(size - 1, col + 1),
      Home: row * size,
      End: row * size + size - 1,
    }
    if (!(event.key in target)) return
    event.preventDefault()
    const next = event.currentTarget.parentElement!.children[target[event.key]]
    if (next instanceof HTMLButtonElement) next.focus()
  }

  return <div className="board" role="group" aria-label="Regional Queens board"
    data-testid="puzzle-board" data-puzzle-id={game.id} data-revision={game.revision}
    aria-busy={busy} style={{ '--size': size } as CSSProperties}>
    {regions.map((line, r) => line.map((region, c) => {
      const index = r * size + c
      const queen = queens[r][c]
      const mark = !queen && notes.has(index)
      const label = queen ? 'queen' : mark ? 'marked' : 'empty'
      return <button key={index} className="cell" data-testid={`cell-${r}-${c}`}
        data-row={r} data-col={c} data-region={region} data-queen={queen} data-mark={mark}
        data-right={c + 1 < size && line[c+1] !== region}
        data-bottom={r + 1 < size && regions[r+1][c] !== region}
        tabIndex={focus === index ? 0 : -1} onFocus={() => setFocus(index)}
        aria-label={`Row ${r+1}, column ${c+1}, region ${region+1}, ${label}`}
        aria-disabled={busy} onKeyDown={e => navigate(e, r, c)}
        onClick={() => play(r,c)}>
        {queen ? <Queen /> : mark ? <X aria-hidden="true" /> : null}
      </button>
    }))}
  </div>
}
