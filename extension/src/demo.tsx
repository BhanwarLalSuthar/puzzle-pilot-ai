import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/dm-sans'
import { Board as Grid } from '../../web/src/Board'
import '../../web/src/style.css'
import './demo.css'
import { demoRegions, puzzles } from './demo-puzzles'
import { Board } from './native/board'

function Demo() {
  const [size, setSize] = useState(4)
  const [index, setIndex] = useState(0)
  const [regions, setRegions] = useState(() => demoRegions(size, index))
  const [position, setPosition] = useState(() => ({
    board: new Board({ regions, queens: [] }), revision: 0, id: crypto.randomUUID(),
  }))
  const { board, revision, id } = position
  const occupied = board.queenIds()
  const status = board.status()

  function start(nextSize: number, nextIndex: number) {
    const nextRegions = demoRegions(nextSize, nextIndex)
    setSize(nextSize)
    setIndex(nextIndex)
    setRegions(nextRegions)
    setPosition({
      board: new Board({ regions: nextRegions, queens: [] }), revision: 0, id: crypto.randomUUID(),
    })
  }
  function toggle(row: number, col: number) {
    const action = row * size + col
    setPosition((previous) => {
      const next = new Board({ regions, queens: previous.board.queenIds() })
      if (next.queenIds().includes(action)) next.remove(action)
      else if (next.legalMask()[action]) next.place(action)
      else return previous
      return { ...previous, board: next, revision: previous.revision + 1 }
    })
  }
  const queens = regions.map((line, row) => line.map((_, col) => occupied.includes(row * size + col)))
  return <>
    <header><div className="wrap"><div className="brand"><img src="/pilot.svg" alt="" />PuzzlePilot</div></div></header>
    <main className="demo wrap">
      <div className="demo-heading">
        <div><h1>Regional Queens</h1><p>Offline demonstration</p></div>
        <label>Board size
          <select value={size} onChange={(event) => start(Number(event.target.value), 0)}>
            {Object.keys(puzzles).map((n) => <option key={n} value={n}>{n} × {n}</option>)}
          </select>
        </label>
      </div>
      <Grid key={id} game={{ size, regions, queens, revision, id }} busy={false} notes={new Set()} play={toggle} />
      <div className="demo-controls">
        <button aria-pressed="true">Queen</button>
        <button onClick={() => start(size, index)}>Reset</button>
        <button data-testid="new-puzzle" onClick={() => start(size, (index + 1) % puzzles[size].length)}>New puzzle</button>
      </div>
      <p className="demo-status" role="status" data-testid="board-status" data-status={status}>
        {status === 'SOLVED' ? 'Puzzle completed' : status === 'DEAD_END' ? 'No legal moves. Remove a queen to continue.' : `${occupied.length} / ${size} queens · Puzzle ${index + 1} of ${puzzles[size].length}`}
      </p>
      <p className="demo-help">Place one queen in each row, column and region. Queens in neighboring squares cannot touch, including diagonally. Click a queen to remove it. To watch the agent, click the PuzzlePilot toolbar icon on this tab.</p>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<Demo />)
// Use the same control implementation as local Play. Chrome owns this page,
// so load the adapter as a packaged script instead of asking Chrome to inject.
const controls = document.createElement('script')
controls.src = chrome.runtime.getURL('content.js')
document.head.append(controls)
