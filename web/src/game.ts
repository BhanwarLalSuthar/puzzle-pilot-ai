import { useEffect, useState } from 'react'

export interface Game {
  id: string
  size: number
  regions: number[][]
  queens: boolean[][]
  revision: number
  can_undo: boolean
  can_redo: boolean
  moves: number
  undos: number
  status: 'IN_PROGRESS' | 'DEAD_END' | 'SOLVED'
}

export class ApiError extends Error {
  constructor(public status: number, detail: string) {
    super(detail)
  }
}

export function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function integer(value: unknown, min = 0, max = Number.MAX_SAFE_INTEGER): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= min && value <= max
}

export function isGame(value: unknown): value is Game {
  if (!object(value) || !integer(value.size, 4, 8)) return false
  const { size } = value
  const matrix = (rows: unknown, valid: (cell: unknown) => boolean) =>
    Array.isArray(rows) && rows.length === size && rows.every(row =>
      Array.isArray(row) && row.length === size && row.every(valid))
  return typeof value.id === 'string' && /^[A-Za-z0-9_-]+$/.test(value.id) &&
    integer(value.revision) && integer(value.moves) && integer(value.undos) &&
    typeof value.can_undo === 'boolean' && typeof value.can_redo === 'boolean' &&
    typeof value.status === 'string' && ['IN_PROGRESS', 'DEAD_END', 'SOLVED'].includes(value.status) &&
    matrix(value.regions, cell => integer(cell, 0, size - 1)) &&
    matrix(value.queens, cell => typeof cell === 'boolean')
}

export async function request(path: string, body?: object, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch('/api/puzzles' + path, {
    ...(body && {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(15000)]) : AbortSignal.timeout(8000),
  })
  const result: unknown = await response.json().catch(() => undefined)
  if (!response.ok) {
    throw new ApiError(response.status, object(result) && typeof result.detail === 'string'
      ? result.detail : 'The local API could not complete the request. Check the server and retry.')
  }
  return result
}

export async function requestGame(path: string, body?: object, signal?: AbortSignal): Promise<Game> {
  const game = await request(path, body, signal)
  if (!isGame(game)) throw new ApiError(502, 'The local API returned an invalid puzzle. Try again.')
  return game
}

// The interval only refreshes the display. Throttled tabs don't lose elapsed time.
export function useClock() {
  const [start, setStart] = useState<number | null>(null)
  const [now, setNow] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    if (start === null) return
    const interval = window.setInterval(() => setNow(performance.now()), 200)
    return () => clearInterval(interval)
  }, [start])
  function run(at: number) {
    if (start === null) {
      setNow(at)
      setStart(at)
    }
  }
  function stop(at: number) {
    if (start !== null) setElapsed(elapsed + at - start)
    setStart(null)
  }
  function reset() {
    setStart(null)
    setElapsed(0)
  }
  const seconds = Math.floor((elapsed + (start === null ? 0 : now - start)) / 1000)
  const time = [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, '0')).join(':')
  return { run, stop, reset, time }
}
