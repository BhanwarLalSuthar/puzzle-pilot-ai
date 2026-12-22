import { Board, type Position } from './board.ts'
import type { ModelId, predict } from './inference.ts'
import { sampler } from './policy.ts'

export const modes = ['classical','supervised-greedy','rl-greedy','rl-sampled',
  'supervised-hybrid','rl-hybrid'] as const
export type Mode = typeof modes[number]
export type Options = {
  seed?: number; temperature?: number
  expanded?: number; generated?: number; evaluations?: number; milliseconds?: number
}
export type Job = { requestId: string; solver: Mode; options?: Options }
export type Stage = 'expand' | 'inference' | 'backtrack'
type Status = 'SOLVED' | 'ALREADY_SOLVED' | 'POLICY_DEAD_END' | 'OBSERVABLE_DEAD_END' |
  'PROVEN_UNSOLVABLE' | 'BUDGET_EXHAUSTED' | 'CANCELLED' | 'RECOGNITION_REJECTED' |
  'MODEL_UNAVAILABLE' | 'INVALID_INPUT' | 'ERROR' | 'ACTION_SELECTED'
type Prediction = Pick<Awaited<ReturnType<typeof predict>>,
  'action'|'mask'|'logits'|'probabilities'|'timing'>
export type Actors = {
  load(id: ModelId): Promise<string>
  infer(id: ModelId, board: Board, draw?: ()=>number, temperature?: number): Promise<Prediction>
}
type Decision = { path: number[]; row: number | null; candidates: number[]
  mask?: number[]; probabilities?: number[]; logits?: number[]; action?: number; forwardMs?:number }

export function verifySolution(initial: Position, actions: readonly number[]) {
  const replay = new Board(initial)
  const placements = actions.map((action,index)=>{
    const [row,col] = replay.decode(action)
    replay.place(action)
    return { order:index+1, action, row, col }
  })
  const ids = replay.queenIds()
  if (replay.status() !== 'SOLVED' || !initial.queens.every(q=>ids.includes(q)))
    throw Error('Incomplete replay')
  return { placements, finalQueens:ids.map(q=>replay.decode(q)) }
}

export function outcome({requestId,solver}: Job, status: Status, reason: string | null) {
  return {
    requestId, solver, status, reason, verified:false,
    model: null as { id:ModelId; sha256:string } | null,
    initial: null as Position | null, existingQueens:[] as [number,number][],
    placements:[] as ReturnType<typeof verifySolution>['placements'],
    finalQueens:[] as [number,number][], decisions:[] as Decision[], traceTruncated:false,
    stats:{ expanded:0, generated:0, evaluations:0, backtracks:0, prunes:0, ranked:0 },
    timing:{ decode:0, recognition:0, load:0, encode:0, inference:0, search:0, verification:0, total:0 },
  }
}
export type Result = ReturnType<typeof outcome>

/** Covered means occupied or still reachable. Iteration order breaks both MRV ties. */
export function chooseRow(board: Board) {
  const n = board.size, legal = board.legalMask()
  const rows = Array.from({length:n},()=>[] as number[])
  const columns = new Uint8Array(n), regions = new Set<number>()
  const filled = new Uint8Array(n)
  for (const a of board.queenIds()) {
    filled[Math.floor(a/n)] = 1
    columns[a%n] = 1
    regions.add(board.regions[a])
  }
  for (let a=0; a<legal.length; a++) if (legal[a]) {
    rows[Math.floor(a/n)].push(a)
    columns[a%n] = 1
    regions.add(board.regions[a])
  }
  if (columns.includes(0) || regions.size !== n) return null
  let row = -1
  for (let r=0; r<n; r++) if (!filled[r]) {
    if (!rows[r].length) return null
    if (row === -1 || rows[r].length < rows[row].length) row = r
  }
  return row === -1 ? null : { row, candidates:rows[row] }
}

const deployment = { expanded:10000, generated:50000, evaluations:10000, milliseconds:2000 }

function settings(mode: Mode, options: Options = {}) {
  const limits = {...deployment,...options}
  if (!modes.includes(mode) || !options || typeof options !== 'object' || Array.isArray(options))
    throw Error('Invalid mode or options')
  for (const [key,value] of Object.entries(options)) {
    if (key === 'seed' || key === 'temperature') {
      if (mode !== 'rl-sampled') throw Error('Sampling requires rl-sampled')
    } else if (!Object.hasOwn(deployment,key) || !Number.isFinite(value) || value < 0 ||
        (key !== 'milliseconds' && !Number.isSafeInteger(value))) throw Error('Invalid budget '+key)
  }
  const {seed=42,temperature=1} = options
  if (!Number.isSafeInteger(seed) || seed<0 || !Number.isFinite(temperature) ||
      temperature<0.1 || temperature>5) throw Error('Invalid sampling options')
  // Fold a safe integer into nonzero xorshift32 state and diffuse adjacent seeds.
  let x = (seed ^ Math.imul(Math.floor(seed/2**32),0x9e3779b9)) + 0x9e3779b9
  x = Math.imul(x ^ (x>>>16),0x85ebca6b)
  x = Math.imul(x ^ (x>>>13),0xc2b2ae35)
  return { limits, temperature, draw:mode==='rl-sampled' ? sampler((x ^ (x>>>16))>>>0 || 1) : undefined }
}

class Budget extends Error {}

export async function solve(initial: Position, job: Job, actors: Actors, single=false,
  progress?: (stage:Stage)=>void): Promise<Result> {
  const start = performance.now()
  const result = outcome(job,'INVALID_INPUT',null)
  const {timing,stats,decisions} = result
  const {solver} = job
  let planning: number | undefined
  try {
    const {limits,temperature,draw} = settings(solver,job.options)
    const live = solver.endsWith('greedy') || solver==='rl-sampled'
    if (single && !live) throw Error('Step requires a live policy')
    if (typeof job.requestId !== 'string' || !job.requestId.trim()) throw Error('Missing request ID')
    const board = new Board(initial)
    const snapshot = result.initial = {regions:initial.regions.map(r=>r.slice()),queens:board.queenIds()}
    result.existingQueens = snapshot.queens.map(q=>board.decode(q))
    const status = board.status()
    if (status==='DEAD_END') {
      result.status='OBSERVABLE_DEAD_END'
      result.reason='No legal placement on the initial board'
      return result
    }
    const id = solver.startsWith('supervised') ? 'V2-D' : 'RL-P2'
    if (status!=='SOLVED' && solver!=='classical') {
      result.status='MODEL_UNAVAILABLE'
      const before = performance.now()
      try { result.model={id,sha256:await actors.load(id)} }
      finally { timing.load=performance.now()-before }
    }
    result.status='ERROR'
    const path:number[]=[]
    const begin = planning = performance.now()
    function check() {
      if (performance.now()-begin >= limits.milliseconds) throw new Budget('milliseconds')
    }
    function charge(key:'expanded'|'generated'|'evaluations') {
      check()
      if (stats[key]>=limits[key]) throw new Budget(key)
      stats[key]++
    }
    function record(decision:Decision) {
      if (decisions.length<256) decisions.push(decision)
      else result.traceTruncated=true
    }
    async function rank(row:number|null,candidates:number[]) {
      charge('evaluations')
      progress?.('inference')
      const p = await actors.infer(id,board,draw,temperature)
      timing.encode+=p.timing.encode
      timing.inference+=p.timing.forward
      check()
      const ranked = p.mask.flatMap((bit,i)=>bit ? [i] : [])
        .sort((a,b)=>p.logits[b]-p.logits[a] || a-b)
      const order = row===null ? ranked : ranked.filter(a=>candidates.includes(a))
      stats.ranked+=order.length
      record({path:path.slice(),row,candidates:order,mask:p.mask,probabilities:p.probabilities,
        logits:p.logits,forwardMs:p.timing.forward,action:row===null ? p.action : undefined})
      return {order,action:p.action}
    }
    async function visit(): Promise<number[] | null> {
      check()
      if (board.status()==='SOLVED') return path.slice()
      charge('expanded')
      progress?.('expand')
      const choice=chooseRow(board)
      if (!choice) { stats.prunes++; return null }
      let {candidates}=choice
      if (solver==='classical') record({...choice,path:path.slice()})
      else candidates=(await rank(choice.row,candidates)).order
      for (const action of candidates) {
        charge('generated')
        board.place(action)
        path.push(action)
        try {
          const solution=await visit()
          if (solution) return solution
        } finally {
          path.pop()
          board.remove(action)
        }
        check()
        stats.backtracks++
        progress?.('backtrack')
      }
      return null
    }

    let actions:number[] | null = []
    if (status!=='SOLVED') {
      if (live) {
        while (board.status()==='IN_PROGRESS') {
          const {action}=await rank(null,[])
          if (single) { result.status='ACTION_SELECTED'; return result }
          board.place(action)
          path.push(action)
        }
        actions=board.status()==='SOLVED' ? path : null
      } else actions=await visit()
      check()
    }
    if (!actions) {
      result.status=live ? 'POLICY_DEAD_END' : 'PROVEN_UNSOLVABLE'
      result.reason=live ? 'Policy reached a dead end' : 'All MRV branches exhausted'
      return result
    }
    const before=performance.now()
    const verified=verifySolution(snapshot,actions)
    timing.verification=performance.now()-before
    if (status!=='SOLVED') check()
    Object.assign(result,verified)
    result.verified=true
    result.status=status==='SOLVED' ? 'ALREADY_SOLVED' : 'SOLVED'
  } catch (error) {
    if (error instanceof Budget) result.status='BUDGET_EXHAUSTED'
    result.reason=error instanceof Error ? error.message : String(error)
  } finally {
    const end=performance.now()
    if (planning!==undefined) timing.search=end-planning
    timing.total=end-start
  }
  return result
}
