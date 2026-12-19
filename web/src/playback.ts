import { useEffect, useState } from 'react'
import { ApiError, request, type Game } from './game'

export const solvers = {
  classical: ['Classical MRV', 'Plans ahead. Tries columns in order in the row with the fewest options.'],
  'supervised-greedy': ['Supervised AI', 'V2-D picks the highest-scoring legal move, one step at a time.'],
  'rl-greedy': ['Reinforcement AI', 'RL-P2 picks the highest-scoring legal move, one step at a time.'],
  'rl-sampled': ['RL Exploration', 'RL-P2 samples one move at a time. Higher temperature spreads the probability across moves.'],
  'supervised-hybrid': ['Supervised + Search', 'MRV chooses a constrained row. V2-D orders its moves for search.'],
  'rl-hybrid': ['RL + Search', 'MRV chooses a constrained row. RL-P2 orders its moves for search.'],
} as const
export type Mode = keyof typeof solvers
export const demos = [
  { size: 6, seed: 83001, title: 'Greedy solve' },
  { size: 6, seed: 83000, title: 'Dead end & recovery' },
  { size: 6, seed: 83007, title: 'Policy split' },
  { size: 8, seed: 83000, title: 'Backtracking' },
]
export interface Candidate { action: number; probability: number }
export interface Placement {
  kind: 'place'
  action: number
  path: number[]
  ranking: Candidate[]
  inference_ms: number | null
  entropy: number | null
  candidates: number[]
  expanded?: number
}
export type Frame = Placement | { kind: 'reject' | 'backtrack'; path: number[]; expanded: number; removed?: number }
const outcomes = {
  SOLVED: 'Solved', DEAD_END: 'Dead end', BUDGET_EXHAUSTED: 'Budget exhausted',
  PROVEN_UNSOLVABLE: 'No completion',
} as const
export interface Trace {
  mode: Mode
  status: keyof typeof outcomes
  frames: Placement[]
  exploration: Frame[]
  actions: number[]
  evaluations: number
  inference_ms: number | null
  total_ms: number
  search: null | {
    expanded: number; generated: number; backtracks: number; pruned: number
    planning_ms: number; budget: string | null
  }
}
interface Result { id: string; revision: number; traces: Trace[] }
export type Phase = 'Idle' | 'Loading' | 'Error' | 'Ready' | 'Running' | 'Paused' | typeof outcomes[keyof typeof outcomes]
export function track(trace: Trace, explore: boolean) {
  return explore && trace.search ? trace.exploration : trace.frames
}
export function phase(trace: Trace, explore: boolean, index: number, running: boolean, replay: boolean): Phase {
  if (index >= track(trace, explore).length) return outcomes[trace.status]
  return running ? 'Running' : index || replay ? 'Paused' : 'Ready'
}

// Each recording is immutable. A fresh request gets its own mounted player.
export function useRecording(game: Game, modes: Mode[], seed: number, temperature: number) {
  const [result, setResult] = useState<Result>()
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const sampling = modes.includes('rl-sampled') ? { seed, temperature } : {}
    request<Result>('/' + game.id + '/lab', {
      revision: game.revision, size: game.size, solvers: modes, ...sampling,
    }, signal).then(data => {
      if (signal.aborted) return
      if (game.id !== data.id || game.revision !== data.revision ||
          data.traces.length !== modes.length || modes.some((m, i) => data.traces[i].mode !== m)) {
        setError('Recording does not match the puzzle or solver.')
      } else setResult(data)
    }).catch(err => {
      if (!signal.aborted) setError(err instanceof ApiError ? err.message : 'Check the local API and retry.')
    })
    return () => controller.abort()
  }, [game, modes, seed, temperature])
  return { traces: result?.traces, error }
}

export function usePlayer(length: number) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [replay, setReplay] = useState(false)
  const ended = index >= length
  const running = playing && !ended
  useEffect(() => {
    if (!running) return
    const id = window.setTimeout(() => setIndex(index + 1), 1250 / speed)
    return () => clearTimeout(id)
  }, [index, running, speed])
  function seek(next: number) {
    setPlaying(false)
    if (next < index) setReplay(true)
    setIndex(Math.max(0, Math.min(length, next)))
  }
  function toggle() {
    if (ended) seek(0)
    setPlaying(!running)
  }
  return { index, ended, running, speed, setSpeed, replay, seek, toggle, length }
}

export function coordinate(action: number, size: number) {
  return `Row ${Math.floor(action / size) + 1}, Column ${action % size + 1}`
}
export function percent(p: number) {
  return p > 0 && p < .0005 ? '<0.1%' : (100 * p).toFixed(1) + '%'
}
export function ms(value?: number | null) {
  return value == null ? '—' : value.toFixed(2) + ' ms'
}
