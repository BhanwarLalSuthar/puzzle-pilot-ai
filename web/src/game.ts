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

export async function request<T = Game>(path: string, body?: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/api/puzzles' + path, {
    ...(body && {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(15000)]) : AbortSignal.timeout(8000),
  })
  const result = await response.json()
  if (!response.ok) {
    throw new ApiError(response.status, typeof result.detail === 'string'
      ? result.detail : 'Could not update this board.')
  }
  return result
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
