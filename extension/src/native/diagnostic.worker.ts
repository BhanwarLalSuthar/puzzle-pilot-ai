import { Board, type Position } from './board.ts'
import type { ModelId } from './inference.ts'
import { decode } from './vision/decode.ts'
import { recognize, toBoard } from './vision/recognize.ts'
import { outcome, solve, type Job, type Stage, type Result } from './search.ts'

const inference = () => import('./inference.ts')
const loadModel = async (id:ModelId) => (await inference()).loadModel(id)
const predict: typeof import('./inference.ts').predict =
  async (...args) => (await inference()).predict(...args)

const actors = {
  async load(id: ModelId) { return (await loadModel(id)).metadata.sha256 },
  infer: predict,
}

type ImageJob = Job & { op:'solveImage'; bytes:ArrayBuffer; preview?:boolean }
export type SearchImage = Result & { observation?:ReturnType<typeof recognize>; preview?:ImageData }

async function solveImage(request:ImageJob, progress?:(stage:Stage)=>void):Promise<SearchImage> {
  const start=performance.now()
  let pixels:ImageData
  try { pixels=await decode(request.bytes) }
  catch (error) {
    const result=outcome(request,'INVALID_INPUT',String(error))
    result.timing.total=result.timing.decode=performance.now()-start
    return result
  }
  const decoded=performance.now()
  const observation=recognize(pixels)
  const result=observation.status==='RECOGNIZED'
    ? await solve({regions:observation.regions,queens:toBoard(observation).queenIds()},request,actors,false,progress)
    : outcome(request,'RECOGNITION_REJECTED',observation.reason)
  result.timing.decode=decoded-start
  result.timing.recognition=observation.timing.recognition
  result.timing.total=performance.now()-start
  return {...result,observation,preview:request.preview ? pixels : undefined}
}

export type Request =
  | ImageJob
  | (Job & {op:'decide'|'solve'; board:Position})
  | {op:'initialize'}
  | {op:'recognize'; bytes:ArrayBuffer}
  | { op: 'image'; id: ModelId; bytes: ArrayBuffer; preview?: boolean }
  | { op: 'load' | 'dispose'; id: ModelId }
  | { op: 'predict'; id: ModelId; board: Position }
  | { op: 'measure'; id: ModelId; board: Position; warmups: number; repeats: number }

async function run(request: Request, progress?:(stage:Stage)=>void) {
  if (request.op==='initialize') return {ready:true}
  if (request.op==='recognize') {
    const start=performance.now()
    const pixels=await decode(request.bytes)
    const elapsed=performance.now()-start
    const observation=recognize(pixels)
    observation.timing.decode=elapsed
    return observation
  }
  if (request.op==='solveImage') return solveImage(request,progress)
  if ('board' in request && 'solver' in request)
    return solve(request.board,request,actors,request.op==='decide',progress)
  const { id } = request
  switch (request.op) {
    case 'image': {
      const start = performance.now()
      const pixels = await decode(request.bytes)
      const decoded = performance.now()
      const observation = recognize(pixels)
      observation.timing.decode = decoded-start
      const prediction = observation.status === 'RECOGNIZED'
        ? await predict(id, toBoard(observation)) : undefined
      observation.timing.total = performance.now()-start
      return { observation, prediction, preview: request.preview ? pixels : undefined }
    }
    case 'load': {
      const { metadata, loadMs, assetMs } = await loadModel(id)
      return { metadata, loadMs, assetMs }
    }
    case 'dispose': return (await inference()).disposeModel(id)
    case 'predict': return predict(id, new Board(request.board))
    case 'measure': {
      const board = new Board(request.board)
      const first = await predict(id, board)
      for (let i=0; i<request.warmups; i++) await predict(id, board)
      const samples = []
      for (let i=0; i<request.repeats; i++) samples.push((await predict(id, board)).timing)
      // Amortize timer quantization for sub-millisecond operations.
      const stages = []
      for (let i=0; i<request.repeats; i++) {
        const start = performance.now()
        for (let j=0; j<100; j++) board.legalMask()
        const masked = performance.now()
        for (let j=0; j<100; j++) board.features()
        stages.push({ mask: (masked-start)/100, encode: (performance.now()-masked)/100 })
      }
      return { first, samples, stages }
    }
  }
}

// Serialize requests so disposal cannot race an in-flight session.run.
let queue = Promise.resolve()
self.onmessage = ({ data }: MessageEvent<{ seq: number; request: Request; progress:boolean }>) => {
  queue = queue.then(async () => {
    try {
      const result = await run(data.request,data.progress ?
        stage=>self.postMessage({seq:data.seq,stage}) : undefined)
      const preview = result && 'preview' in result && result.preview
      self.postMessage({ seq: data.seq, result }, { transfer: preview ? [preview.data.buffer] : [] })
    } catch (error) {
      self.postMessage({ seq: data.seq, error: String(error) })
    }
  })
}
