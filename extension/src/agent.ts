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
  position,
  Rejection,
  speeds,
  verify,
  type Mode,
  type Options,
  type Position,
  type State,
} from './core.ts'
import { connect, delay, reconcile, type Adapter, type Binding, type Snapshot } from './adapter.ts'
import { analyze, capabilities, ServiceError } from './api.ts'

const now = () => performance.now()
function measurements() {
  return {
    capture: [] as number[],
    recognition: [] as number[],
    inference: [] as number[],
    planning: [] as number[],
    dispatch: [] as number[],
    modelAccess: [] as number[],
    api: [] as number[],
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
  interruption?: 'service' | 'capture'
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
      recognitionRejected: false, interruption: undefined,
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
        this.move('CHECKING_CONNECTION', 'Checking vision service…')
        const available = await capabilities(options.port, signal)
        signal.throwIfAborted()
        this.service(available)
        if (!available.modes.includes(options.mode)) throw new Rejection('Model unavailable.')
        await this.play(adapter, options, signal, metrics)
      })
    } catch (error) {
      if (signal.aborted) return
      if (error instanceof ServiceError) this.service(error.service)
      if (error instanceof CaptureDenied) this.capture(selected, 'denied')
      const paused = error instanceof Interrupted || error instanceof ServiceError
      this.move(
        paused ? 'PAUSED' : error instanceof Rejection ? 'REJECTED' : 'ERROR',
        error instanceof Error ? error.message : String(error),
        {
          mismatch: error instanceof Mismatch, target: undefined, probability: undefined,
          interruption: error instanceof ServiceError ? 'service'
            : error instanceof CaptureDenied ? 'capture' : undefined,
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
    { port, mode, speed }: Options,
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
      const op = page.solved || plan ? 'observe' : live ? 'step' : 'solve'
      if (op === 'step') this.move('DECIDING', 'Recognizing and selecting one move…')
      if (op === 'solve') this.move('PLANNING', 'Recognizing and checking the plan…')
      const requestStart = now()
      const response = analyze(port, signal, capture.png, op, mode, metrics.verified)
      capture = null
      const v = await response
      metrics.api.push(now() - requestStart)
      if (v.timings_ms.model_load) metrics.modelAccess.push(v.timings_ms.model_load)
      signal.throwIfAborted()
      metrics.recognition.push(v.timings_ms.recognition)
      if (v.timings_ms.inference) metrics.inference.push(v.timings_ms.inference)
      if (op === 'solve') metrics.planning.push(v.timings_ms.search)
      if (!(await stable(page))) {
        retry('Layout changed repeatedly. Let Play settle and resume.')
        continue
      }
      signal.throwIfAborted()
      if (v.recognition_status !== 'RECOGNIZED') {
        metrics.rejections.push(v.recognition_status)
        const reason = v.recognition_status.replaceAll('_', ' ').toLowerCase() +
          '. Uncover the whole board, adjust zoom and resume.'
        if (transient(v.recognition_status) && metrics.recaptures < 3) {
          retry(reason)
          continue
        }
        return this.move('PAUSED', reason, { recognitionRejected: true })
      }
      const board = position(v)
      if (predicted) verify(predicted, board)
      if (page.solved !== (v.initial_board_status === 'SOLVED'))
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
      if (v.initial_board_status === 'DEAD_END')
        return this.move('DEAD_END', 'No legal moves. Take control or undo in Play.')
      if (v.initial_board_status !== 'IN_PROGRESS') throw new Rejection('Unknown board state')
      if (op !== 'observe') {
        if (
          live
            ? v.overall_status !== 'ACTION_SELECTED' || v.placements.length !== 1
            : v.overall_status !== 'VERIFIED_SOLUTION' ||
              v.verification_status !== 'VERIFIED' ||
              v.placements.length !== board.size - board.queens.length
        )
          throw new Rejection(v.solver_status)
        const actions = v.placements.map(({ row, col, action }) => {
          if (v.cells[action]?.row !== row || v.cells[action]?.col !== col)
            throw new Rejection('Action mismatch')
          return action
        })
        if (!live) plan = actions
      }
      const action = plan ? plan[0] : v.placements[0].action
      const next = expected(board, action)
      const { row, col, center } = v.cells[action]
      const point = cssPoint(center, [v.image_width, v.image_height], page.viewport)
      this.move('EXECUTING', 'Place row ' + (row + 1) + ', column ' + (col + 1), {
        target: action,
        probability: v.statistics.probability,
      })
      await delay(speeds[speed], signal)
      signal.throwIfAborted()
      if (!(await stable(page))) {
        retry('Layout changed repeatedly. Let Play settle and resume.')
        continue
      }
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
