import { Interrupted, type Mode, type Position, type Service } from '../core.ts'
import { Board } from './board.ts'
import { Client } from './client.ts'
import { modes, verifySolution, type Job, type Result } from './search.ts'
import type { ModelId } from './inference.ts'
import type { Observation } from './vision/recognize.ts'

export function actor(mode: Mode): ModelId | undefined {
  return mode === 'classical' ? undefined : mode.startsWith('supervised') ? 'V2-D' : 'RL-P2'
}

export function reconstruct(observation: Extract<Observation, { status: 'RECOGNIZED' }>): Position {
  const ids = (matrix: boolean[][]) => matrix.flat().flatMap((v, i) => v ? [i] : [])
  const { regions, grid } = observation
  const queens = ids(observation.queens)
  const notes = ids(observation.notes)
  const size = new Board({ regions, queens }).size
  if (grid.size !== size || grid.cells.length !== size * size ||
      [observation.notes, observation.queens].some(m => m.length !== size ||
        m.some(row => row.length !== size || row.some(x => typeof x !== 'boolean'))) ||
      notes.some(i => queens.includes(i))) throw Error('Invalid recognized position')
  return { size, regions, queens, notes }
}

export class NativeFailure extends Interrupted {
  code: string
  constructor(code: string, reason: string) {
    super(reason)
    this.code = code
  }
}

/** One dedicated client per panel. Only an explicit initialization can replace a lost worker. */
export class NativeRuntime {
  private client?: Client
  private loaded = new Set<ModelId>()
  private failure: (reason: string) => void
  startup?: number

  constructor(failure: (reason: string) => void) { this.failure = failure }

  capabilities(): Service {
    return { connection: 'Connected', vision: 'available', modes: [...modes] }
  }

  get running() { return !!this.client?.alive }

  ready(id: ModelId) { return this.loaded.has(id) }

  private async call<T>(signal: AbortSignal, send: (client: Client) => Promise<T>) {
    signal.throwIfAborted()
    const client = this.client
    if (!client?.alive) throw new NativeFailure('WORKER', 'Worker unavailable. Resume to restart.')
    const cancel = () => this.cancel()
    signal.addEventListener('abort', cancel, { once: true })
    const timer = setTimeout(cancel, 15000)
    try {
      const result = await send(client)
      signal.throwIfAborted()
      if (!client.alive) throw Error('Worker interrupted')
      return result
    } catch (error) {
      signal.throwIfAborted()
      throw new NativeFailure(client.alive ? 'RUNTIME' : 'WORKER', client.alive
        ? String(error) : 'Local worker stopped or timed out. Review Play and resume.')
    } finally {
      clearTimeout(timer)
      signal.removeEventListener('abort', cancel)
    }
  }

  async initialize(signal: AbortSignal) {
    signal.throwIfAborted()
    const start = performance.now()
    if (!this.client?.alive) {
      this.loaded.clear()
      this.client = new Client(reason => {
        this.loaded.clear()
        this.failure(reason)
      })
    }
    await this.check(signal)
    this.startup ??= performance.now() - start
    return this.capabilities()
  }

  async check(signal: AbortSignal) {
    const reply = await this.call(signal, c => c.request({ op: 'initialize' }))
    if (!reply || typeof reply !== 'object' || !('ready' in reply) || reply.ready !== true)
      throw new NativeFailure('WORKER', 'Invalid worker response.')
  }

  async load(id: ModelId, signal: AbortSignal) {
    try {
      await this.call(signal, c => c.request({ op: 'load', id }))
      signal.throwIfAborted()
      this.loaded.add(id)
    } catch (error) {
      signal.throwIfAborted()
      if (error instanceof NativeFailure && error.code === 'WORKER') throw error
      this.cancel()
      throw new NativeFailure('MODEL', id + ' unavailable. Check the local build. ' + String(error))
    }
  }

  async recognize(png: string, signal: AbortSignal) {
    if (!png.startsWith('data:image/png;base64,')) throw Error('Invalid Chrome capture')
    const bytes = await (await fetch(png, { signal })).arrayBuffer()
    return this.call(signal, c => c.recognize(bytes))
  }

  decide(board: Position, mode: Mode, step: number, signal: AbortSignal) {
    return this.compute(board, mode, step, signal)
  }
  solve(board: Position, mode: Mode, signal: AbortSignal) {
    return this.compute(board, mode, undefined, signal)
  }
  private async compute({ regions, queens }: Position, solver: Mode, step: number | undefined,
                        signal: AbortSignal) {
    const job: Job = { solver, requestId: crypto.randomUUID() }
    if (solver === 'rl-sampled') job.options = { seed: 42 + (step ?? 0) }
    const board = { regions, queens }
    const result = await this.call(signal, c =>
      step === undefined ? c.solve(board, job) : c.decide(board, job))
    if (result.requestId !== job.requestId || result.solver !== solver)
      throw new NativeFailure('STALE', 'Stale solver result. Resume to rescan.')
    if (result.status !== (step === undefined ? 'SOLVED' : 'ACTION_SELECTED'))
      throw new NativeFailure(result.status, result.status + ' · ' + result.reason)
    return result
  }

  verify(board: Position, result: Result) {
    if (!result.verified || result.status !== 'SOLVED') throw Error('Unverified plan')
    const actions = result.placements.map(p => p.action)
    verifySolution(board, actions)
    return actions
  }

  cancel() {
    this.loaded.clear()
    this.client?.cancel()
  }
  dispose() {
    this.loaded.clear()
    this.client?.dispose()
    this.client = undefined
  }
}
