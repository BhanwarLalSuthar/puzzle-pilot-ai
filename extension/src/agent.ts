import {
  active,
  CaptureDenied,
  transient,
  type Capture,
  type Page,
  type Service,
  allowed,
  cssPoint,
  expected,
  Interrupted,
  Mismatch,
  Rejection,
  speeds,
  verify,
  type Mode,
  type Options,
  type Position,
  type State,
} from './core.ts'
import { connect, delay, reconcile, type Adapter, type Binding, type Snapshot } from './adapter.ts'
import { NativeFailure, NativeRuntime, actor, reconstruct } from './native/runtime.ts'
import { Board } from './native/board.ts'

const now = () => performance.now()
function measurements() {
  return {
    capture: [] as number[],
    recognition: [] as number[],
    inference: [] as number[],
    planning: [] as number[],
    dispatch: [] as number[],
    modelAccess: [] as number[],
    decode: [] as number[],
    dimensions: [] as number[][],
    interaction: [] as number[],
    verification: [] as number[],
    actions: [] as number[],
    verified: 0,
    total: 0,
    recaptures: 0,
    rejections: [] as string[],
  }
}
export type Report = {
  run: string
  state: State
  message: string
  metrics: ReturnType<typeof measurements>
  board?: Position
  target?: number
  probability?: number
  mismatch?: boolean
  recognitionRejected?: boolean
  failure?: string
  interruption?: 'capture'
  page?: Page
  mode?: Mode
}
export const initial: Report = {
  run: '',
  state: 'IDLE',
  message: 'Ready when you are.',
  board: undefined,
  target: undefined,
  probability: undefined,
  mismatch: false,
  metrics: measurements(),
}

export class Agent {
  report = initial
  readonly runtime = new NativeRuntime(reason => {
    if (active(this.report.state)) {
      this.report.failure = 'WORKER'
      this.cancel('PAUSED', reason)
    } else {
      this.service({connection:'Offline',vision:'unavailable',modes:[],issue:reason})
    }
  })
  private binding?: Binding
  private controller?: AbortController
  private draining = Promise.resolve()
  private publish: (report: Report) => void
  private service: (value: Service) => void
  private capture: (page: Page, value: Capture) => void
  constructor(
    publish: (report: Report) => void,
    service: (value: Service) => void,
    capture: (page: Page, value: Capture) => void,
  ) {
    this.publish = publish
    this.service = service
    this.capture = capture
  }

  private move(state: State, message: string, changes: Partial<Report> = {}) {
    if (!allowed(this.report.state, state))
      throw Error('Invalid transition ' + this.report.state + ' → ' + state)
    this.report = { ...this.report, ...changes, state, message }
    this.publish(this.report)
  }

  cancel(state: 'PAUSED' | 'USER_CONTROL' | 'STOPPED', reason?: string) {
    if (!allowed(this.report.state, state)) return
    this.controller?.abort()
    this.move(
      state,
      reason ??
        {
          PAUSED: 'Resume to scan the board again.',
          USER_CONTROL: 'You have control. All placements stay in place.',
          STOPPED: 'Agent stopped.',
        }[state],
      { target: undefined, probability: undefined },
    )
  }

  async start(options: Options, selected: Page, resume = false) {
    if (active(this.report.state) || (resume && this.report.state !== 'PAUSED')) return
    const previous = resume ? this.binding : undefined
    if (!resume) this.binding = undefined
    const controller = (this.controller = new AbortController())
    const { signal } = controller
    const run = crypto.randomUUID()
    const metrics = measurements()
    const start = now()
    const drained = this.draining
    let release!: () => void
    this.draining = new Promise<void>((resolve) => { release = resolve })
    this.move('CHECKING_PAGE', 'Checking local Play…', {
      ...initial, run, metrics, page: selected, mode: options.mode,
      failure: undefined, recognitionRejected: false, interruption: undefined,
      board: resume ? this.report.board : undefined,
    })
    try {
      await drained
      signal.throwIfAborted()
      await navigator.locks.request('puzzlepilot-agent', { ifAvailable: true }, async (lock) => {
        if (!lock) throw new Rejection('Another run is active. Wait for it to stop.')
        const adapter = await connect(
          run,
          signal,
          (reason) => {
            if (!signal.aborted) this.cancel('PAUSED', reason)
          },
          selected,
          previous,
        )
        signal.throwIfAborted()
        this.binding = adapter.binding
        this.move('CHECKING_RUNTIME', 'Checking local vision…')
        const available = await this.runtime.initialize(signal)
        signal.throwIfAborted()
        this.service(available)
        if (!available.modes.includes(options.mode)) throw new Rejection('Model unavailable.')
        await this.play(adapter, options, signal, metrics)
      })
    } catch (error) {
      if (signal.aborted) return
      if (error instanceof CaptureDenied) this.capture(selected, 'denied')
      const paused = error instanceof Interrupted
      this.move(
        paused ? 'PAUSED' : error instanceof Rejection ? 'REJECTED' : 'ERROR',
        error instanceof Error ? error.message : String(error),
        {
          mismatch: error instanceof Mismatch, target: undefined, probability: undefined,
          failure: error instanceof NativeFailure ? error.code : undefined,
          interruption: error instanceof CaptureDenied ? 'capture' : undefined,
        },
      )
    } finally {
      controller.abort()
      release()
      metrics.total = now() - start
      if (this.report.run === run) this.publish({ ...this.report })
    }
  }

  private async play(
    adapter: Adapter,
    { mode, speed }: Options,
    signal: AbortSignal,
    metrics: ReturnType<typeof measurements>,
  ) {
    const run = this.report.run
    const live = mode !== 'classical' && !mode.endsWith('hybrid')
    let plan: number[] | undefined
    let predicted: Position | undefined
    let revision: number | undefined
    let verifyStart: number | undefined
    const send = adapter.send
    async function read() {
      const page = await send({ kind: 'read' })
      signal.throwIfAborted()
      if (page.puzzle !== adapter.binding.puzzle) throw new Interrupted('Puzzle replaced.')
      return page
    }
    const stable = async (before: Snapshot) => {
      const page = await read()
      if (page.busy || page.revision !== before.revision || page.solved !== before.solved)
        throw new Interrupted('Board changed. Resume to recheck.')
      return page.layout === before.layout && page.dialog === before.dialog
    }
    const settle = async (after?: number) => {
      const deadline = now() + 5000
      let page = await read()
      while (page.busy || page.revision === after) {
        if (now() > deadline)
          throw new Mismatch('No confirmed placement. Check Play before restarting.')
        await delay(65, signal)
        page = await read()
      }
      if (after !== undefined && page.revision !== after + 1)
        throw new Mismatch('Unexpected revision')
      return page
    }
    const retry = (message: string) => {
      signal.throwIfAborted()
      if (metrics.recaptures >= 3) throw new Interrupted(message)
      metrics.recaptures++
      this.move('CAPTURING', 'Scanning again (' + metrics.recaptures + '/3)…', {
        target: undefined, probability: undefined,
      })
    }
    let page = await settle()
    if (!page.solved) await send({ kind: 'queen', before: page })
    revision = page.revision
    signal.throwIfAborted()
    this.move('CAPTURING', 'Observing local Play…')
    for (;;) {
      signal.throwIfAborted()
      page = await settle()
      if (page.revision !== revision) throw new Interrupted('Unexpected puzzle update.')
      if (page.dialog) {
        await send({ kind: 'close', before: page })
        await delay(100, signal)
        page = await settle()
        if (!page.solved || page.dialog || page.revision !== revision)
          throw new Mismatch('Check completion dialog.')
      }
      let capture = await adapter.capture(page)
      signal.throwIfAborted()
      if (capture) {
        metrics.capture.push(capture.elapsed)
        this.capture(adapter.binding, 'verified')
      }
      if (!capture || !(await stable(page))) {
        retry('Layout changed repeatedly. Let Play settle and resume.')
        continue
      }
      signal.throwIfAborted()
      this.move('RECOGNIZING', 'Reading the visible puzzle…')
      const response = this.runtime.recognize(capture.png, signal)
      capture = null
      const v = await response
      signal.throwIfAborted()
      metrics.dimensions.push([v.width, v.height])
      metrics.decode.push(v.timing.decode)
      metrics.recognition.push(v.timing.recognition)
      if (!(await stable(page))) {
        retry('Layout changed repeatedly. Let Play settle and resume.')
        continue
      }
      signal.throwIfAborted()
      if (v.status !== 'RECOGNIZED') {
        metrics.rejections.push(v.reason)
        const reason = v.reason.replaceAll('_', ' ') +
          '. Clear overlays or keyboard focus, fit the board and resume.'
        if ((transient(v.reason) || ['Uncertain symbol', 'Ambiguous separator',
          'INCOMPLETE_BOARD', 'MULTIPLE_CANDIDATES'].includes(v.reason)) && metrics.recaptures < 3) {
          retry(reason)
          continue
        }
        return this.move('PAUSED', reason, { recognitionRejected: true })
      }
      const board = reconstruct(v)
      if (predicted) verify(predicted, board)
      const current = new Board(board)
      if (page.solved !== (current.status() === 'SOLVED'))
        throw new Mismatch('Completion mismatch')
      if (verifyStart !== undefined) {
        metrics.verification.push(now() - verifyStart)
        metrics.verified++
        verifyStart = undefined
      }
      predicted = board
      this.move('VERIFYING', 'Checking the recognized position…', {
        board,
        target: undefined,
        probability: undefined,
      })
      if (page.solved) return this.move('COMPLETED', 'All queens verified.')
      if (current.status() === 'DEAD_END')
        return this.move('DEAD_END', 'No legal moves. Take control or undo in Play.')
      let action: number
      let probability: number | undefined
      if (!plan) {
        const id = actor(mode)
        if (id && !this.runtime.ready(id)) {
          this.move('LOADING', 'Loading and checking ' + id + '…')
          const start = now()
          await this.runtime.load(id, signal)
          signal.throwIfAborted()
          metrics.modelAccess.push(now() - start)
        }
        if (live) this.move('DECIDING', 'Selecting one legal move…')
        else this.move('PLANNING', 'Searching and replaying the plan…')
        const result = live
          ? await this.runtime.decide(board, mode, metrics.verified, signal)
          : await this.runtime.solve(board, mode, signal)
        signal.throwIfAborted()
        if (result.stats.evaluations) metrics.inference.push(result.timing.inference)
        if (live) {
          const decision = result.decisions[0]
          if (result.decisions.length !== 1 || decision.action === undefined)
            throw new Rejection('Missing live decision')
          action = decision.action
          probability = decision.probabilities?.[action]
        } else {
          metrics.planning.push(result.timing.search)
          plan = this.runtime.verify(board, result)
          action = plan[0]
        }
        this.move('VERIFYING', 'Checking the target…')
      } else action = plan[0]
      if (!current.legalMask()[action]) throw new Rejection('Illegal action')
      const next = expected(board, action)
      const [row, col] = current.decode(action)
      const { x, y } = v.grid.cells[action]
      const point = cssPoint([x, y], [v.width, v.height], page.viewport)
      this.move('EXECUTING', 'Place row ' + (row + 1) + ', column ' + (col + 1), {
        target: action,
        probability,
      })
      await delay(speeds[speed], signal)
      signal.throwIfAborted()
      if (!(await stable(page))) {
        retry('Layout changed repeatedly. Let Play settle and resume.')
        continue
      }
      signal.throwIfAborted()
      await this.runtime.check(signal)
      signal.throwIfAborted()
      const click = now()
      const target = { row, col, point }
      let updated: Snapshot
      try {
        await send({ kind: 'place', before: page, target })
        signal.throwIfAborted()
        metrics.dispatch.push(now() - click)
        metrics.actions.push(action)
        this.move('VERIFYING', 'Waiting for Play to confirm…')
        updated = await settle(revision)
      } catch (error) {
        if (signal.aborted) {
          // Keep the lock while inspecting the one in-flight toggle. No second dispatch.
          const accepted = await reconcile(adapter.binding, page.revision, target).catch(() => false)
          if (this.report.run === run) {
            this.report = {
              ...this.report,
              message: this.report.message + (accepted
                ? ' Play accepted the last move.' : ' Check the last move in Play.'),
            }
            this.publish(this.report)
          }
        }
        throw error
      }
      signal.throwIfAborted()
      metrics.interaction.push(now() - click)
      verifyStart = now()
      revision = updated.revision
      predicted = next
      plan?.shift()
      // Let Play finish its symbol animation before sampling the next frame.
      await delay(215, signal)
      signal.throwIfAborted()
      this.move('CAPTURING', 'Verifying the last move…')
    }
  }
}
