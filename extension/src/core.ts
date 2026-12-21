export const modes = {
  classical: 'Fast Solve',
  'supervised-greedy': 'Supervised AI',
  'rl-greedy': 'Reinforcement AI',
  'rl-sampled': 'RL Exploration',
  'supervised-hybrid': 'AI + Search',
  'rl-hybrid': 'RL + Search',
}
export type Mode = keyof typeof modes
export const speeds = { Slow: 1400, Normal: 580, Fast: 0 }
export const ports = [8000, 8001, 8002] as const
export type Port = (typeof ports)[number]
export type Options = { mode: Mode; speed: keyof typeof speeds; port: Port }

export const transitions = {
  IDLE: ['CHECKING_PAGE'],
  CHECKING_PAGE: ['CHECKING_CONNECTION'],
  CHECKING_CONNECTION: ['CAPTURING'],
  CAPTURING: ['RECOGNIZING', 'CAPTURING'],
  RECOGNIZING: ['PLANNING', 'DECIDING', 'VERIFYING', 'CAPTURING'],
  PLANNING: ['VERIFYING', 'CAPTURING'],
  DECIDING: ['VERIFYING', 'CAPTURING'],
  VERIFYING: ['EXECUTING', 'CAPTURING', 'COMPLETED', 'DEAD_END'],
  EXECUTING: ['VERIFYING', 'CAPTURING'],
  PAUSED: ['CHECKING_PAGE', 'USER_CONTROL', 'STOPPED'],
  COMPLETED: ['CHECKING_PAGE'],
  DEAD_END: ['CHECKING_PAGE'],
  STOPPED: ['CHECKING_PAGE'],
  USER_CONTROL: ['CHECKING_PAGE'],
  ERROR: ['CHECKING_PAGE'],
  REJECTED: ['CHECKING_PAGE'],
}
export type State = keyof typeof transitions
export function active(state: State) {
  return state !== 'PAUSED' && !transitions[state].includes('CHECKING_PAGE')
}
export function allowed(from: State, to: State) {
  return (
    transitions[from].includes(to) ||
    (active(from) && ['PAUSED', 'USER_CONTROL', 'STOPPED', 'ERROR', 'REJECTED'].includes(to))
  )
}
export function supported(url?: string) {
  if (!url) return false
  const u = new URL(url)
  return (
    ['127.0.0.1', 'localhost'].includes(u.hostname) &&
    u.protocol === 'http:' &&
    ['5173', '5174', '5175'].includes(u.port) &&
    u.pathname === '/' &&
    ['', '#play'].includes(u.hash) &&
    !u.username &&
    !u.password
  )
}

export type Pair = [number, number]
export type Position = { size: number; regions: number[][]; queens: number[]; notes: number[] }
export type Vision = {
  api_version: string
  recognition_status: string
  overall_status: string
  solver_status: string
  verification_status: string
  initial_board_status: string
  solver: Mode
  size: number
  existing_queens: Pair[]
  notes: Pair[]
  regions: number[][]
  image_width: number
  image_height: number
  placements: { action: number; row: number; col: number }[]
  cells: { row: number; col: number; center: Pair }[]
  statistics: { probability?: number }
  timings_ms: Record<string, number>
}
export class Rejection extends Error {}
export class Mismatch extends Error {}
export class Interrupted extends Error {}

export function position(v: Vision): Position {
  if (v.api_version !== 'v1' || v.recognition_status !== 'RECOGNIZED')
    throw new Rejection(v.recognition_status || 'Incompatible recognition')
  const n = v.size
  const index = ([r, c]: Pair) => {
    if (![r, c].every((i) => Number.isInteger(i) && i >= 0 && i < n))
      throw new Rejection('Invalid cell')
    return r * n + c
  }
  if (
    !Number.isInteger(n) ||
    n < 4 ||
    n > 8 ||
    v.regions.length !== n ||
    v.regions.some(
      (row) => row.length !== n || row.some((x) => !Number.isInteger(x) || x < 0 || x >= n),
    ) ||
    new Set(v.regions.flat()).size !== n ||
    v.cells.length !== n * n ||
    v.cells.some(({ row, col }, i) => index([row, col]) !== i)
  )
    throw new Rejection('Invalid grid')
  const queens = v.existing_queens.map(index)
  const notes = v.notes.map(index)
  if (new Set([...queens, ...notes]).size !== queens.length + notes.length)
    throw new Rejection('Conflicting symbols')
  return { size: n, regions: v.regions, queens, notes }
}

export function expected(p: Position, action: number): Position {
  if (!Number.isInteger(action) || action < 0 || action >= p.size ** 2 || p.queens.includes(action))
    throw new Rejection('Invalid or duplicate placement')
  return {
    ...p,
    queens: [...p.queens, action].sort((a, b) => a - b),
    notes: p.notes.filter((i) => i !== action),
  }
}
export function verify(previous: Position, observed: Position) {
  if (JSON.stringify(previous) !== JSON.stringify(observed))
    throw new Mismatch('The observed puzzle differs from the expected position.')
}
export function cssPoint([x, y]: Pair, [w, h]: Pair, [width, height]: Pair): Pair {
  if (
    ![w, h, width, height].every((v) => Number.isFinite(v) && v > 0) ||
    !(x > 0 && x < w && y > 0 && y < h)
  )
    throw new Rejection('Invalid screenshot geometry')
  return [(x * width) / w, (y * height) / h]
}
