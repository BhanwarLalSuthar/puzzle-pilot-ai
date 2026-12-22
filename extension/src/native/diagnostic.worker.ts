import { Board, type Position } from './board.ts'
import { disposeModel, loadModel, predict, type ModelId } from './inference.ts'
import { decode } from './vision/decode.ts'
import { recognize, toBoard } from './vision/recognize.ts'

export type Request =
  | { op: 'image'; id: ModelId; bytes: ArrayBuffer; preview?: boolean }
  | { op: 'load' | 'dispose'; id: ModelId }
  | { op: 'predict'; id: ModelId; board: Position }
  | { op: 'measure'; id: ModelId; board: Position; warmups: number; repeats: number }

async function run(request: Request) {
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
    case 'dispose': return disposeModel(id)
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
self.onmessage = ({ data }: MessageEvent<{ seq: number; request: Request }>) => {
  queue = queue.then(async () => {
    try {
      const result = await run(data.request)
      const preview = result && 'preview' in result && result.preview
      self.postMessage({ seq: data.seq, result }, { transfer: preview ? [preview.data.buffer] : [] })
    } catch (error) {
      self.postMessage({ seq: data.seq, error: String(error) })
    }
  })
}
