import { useEffect, useState } from 'react'
import { ApiError, integer, object, request, type Game } from './game'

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

function matchesRecording(data: unknown, game: Game, modes: Mode[]): data is Result {
  if (!object(data) || data.id !== game.id || data.revision !== game.revision ||
      !Array.isArray(data.traces) || data.traces.length !== modes.length) return false
  const action = (value: unknown): value is number => integer(value, 0, game.size ** 2 - 1)
  const path = (value: unknown): value is number[] =>
    Array.isArray(value) && value.length <= game.size && new Set(value).size === value.length && value.every(action)
  const time = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0
  const optionalTime = (value: unknown) => value === null || time(value)
  function frame(value: unknown): value is Frame {
    if (!object(value) || !path(value.path)) return false
    if (value.kind === 'reject') return integer(value.expanded)
    if (value.kind === 'backtrack') return integer(value.expanded) && action(value.removed)
    return value.kind === 'place' && action(value.action) && !value.path.includes(value.action) &&
      path(value.candidates) && optionalTime(value.inference_ms) && optionalTime(value.entropy) &&
      (value.expanded === undefined || integer(value.expanded)) &&
      Array.isArray(value.ranking) && value.ranking.length <= game.size ** 2 &&
      value.ranking.every(c => object(c) && action(c.action) && typeof c.probability === 'number' &&
        time(c.probability) && c.probability <= 1)
  }
  return data.traces.every((trace, i) => {
    if (!object(trace) || trace.mode !== modes[i] || typeof trace.status !== 'string' ||
        !Object.hasOwn(outcomes, trace.status) || !path(trace.actions) ||
        !Array.isArray(trace.frames) || trace.frames.length !== trace.actions.length ||
        !Array.isArray(trace.exploration) || trace.exploration.length > 768 || !trace.exploration.every(frame) ||
        !integer(trace.evaluations, 0, 256) || !optionalTime(trace.inference_ms) || !time(trace.total_ms)) return false
    const actions = trace.actions
    if (!trace.frames.every((f, j) => frame(f) && f.kind === 'place' &&
      f.action === actions[j] && f.path.length === j && f.path.every((a, k) => a === actions[k]),
    )) return false
    const search = trace.search
    return search === null || (object(search) &&
      [search.expanded, search.generated, search.backtracks, search.pruned].every(n => integer(n)) &&
      time(search.planning_ms) && (search.budget === null || typeof search.budget === 'string'))
  })
}
export type Phase = 'Idle' | 'Loading' | 'Error' | 'Ready' | 'Running' | 'Paused' | typeof outcomes[keyof typeof outcomes]
export function track(trace: Trace, explore: boolean) {
  return explore && trace.search ? trace.exploration : trace.frames
}
export function position(trace: Trace, explore: boolean, index: number) {
  const frames = track(trace, explore)
  const frame = frames[index]
  if (frame) return { frame, path: frame.path }
  const last = explore ? frames.at(-1) : undefined
  // A budget stop can leave an attempted placement on the board without a plan.
  const path = last ? last.kind === 'place' ? [...last.path, last.action] : last.path : trace.actions
  return { frame, path }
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
    request('/' + game.id + '/lab', {
      revision: game.revision, size: game.size, solvers: modes, ...sampling,
    }, signal).then(data => {
      if (signal.aborted) return
      if (!matchesRecording(data, game, modes)) {
        setError('The recording is invalid or does not match the puzzle or solver. Try again.')
      } else setResult(data)
    }).catch(err => {
      if (!signal.aborted) setError(err instanceof ApiError ? err.message : 'Check the local API and retry.')
    })
    return () => controller.abort()
  }, [game, modes, seed, temperature])
  return { traces: result?.traces, error }
}

const STEP_MS = 1250

export function usePlayer(length: number) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [replay, setReplay] = useState(false)
  const ended = index >= length
  const running = playing && !ended
  useEffect(() => {
    if (!running) return
    const id = window.setTimeout(() => setIndex(index + 1), STEP_MS / speed)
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
  return { index, ended, running, speed, setSpeed, replay, seek, toggle, length,
    duration: length * STEP_MS / speed / 1000 }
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
