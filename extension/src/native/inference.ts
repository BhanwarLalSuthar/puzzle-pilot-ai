import * as ort from 'onnxruntime-web/wasm'
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { Board } from './board.ts'
import { policy } from './policy.ts'

export type ModelId = 'V2-D' | 'RL-P2'
type Metadata = { sha256: string; bytes: number; input: (string | number)[]; output: string[] }
ort.env.wasm.numThreads = 1
ort.env.wasm.proxy = false
ort.env.wasm.wasmPaths = { wasm: new URL(wasm, self.location.href).href }

async function asset(file: string) {
  try {
    const res = await fetch('/models/' + file, { redirect: 'error', credentials: 'omit' })
    if (!res.ok) throw Error(String(res.status))
    return res
  } catch (cause) {
    throw Error('Cannot load ' + file + '. Export the browser models and rebuild the extension.', { cause })
  }
}

export async function getModelMetadata(id: ModelId): Promise<Metadata> {
  if (id !== 'V2-D' && id !== 'RL-P2') throw Error('Unsupported actor')
  const metadata = await (await asset('metadata.json')).json()
  if (!metadata[id]?.sha256) throw Error('Missing metadata for ' + id)
  return metadata[id]
}

async function initialize(id: ModelId) {
  const start = performance.now()
  const metadata = await getModelMetadata(id)
  const bytes = await (await asset(id + '.onnx')).arrayBuffer()
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  const hex = Array.from(hash, x => x.toString(16).padStart(2,'0')).join('')
  if (hex !== metadata.sha256 || bytes.byteLength !== metadata.bytes) throw Error(id + ' checksum mismatch')
  const ready = performance.now()
  try {
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] })
    return { session, metadata, assetMs: ready-start, loadMs: performance.now()-start }
  } catch (cause) {
    throw Error('WASM initialization failed for ' + id + ' — ' + String(cause))
  }
}

const sessions = new Map<ModelId, ReturnType<typeof initialize>>()

export function loadModel(id: ModelId) {
  const existing = sessions.get(id)
  if (existing) return existing
  const pending = initialize(id).catch(error => {
    sessions.delete(id)
    throw error
  })
  sessions.set(id,pending)
  return pending
}

export async function disposeModel(id: ModelId) {
  const entry = sessions.get(id)
  if (!entry) return
  sessions.delete(id)
  await (await entry).session.release()
}

export async function predict(id: ModelId, board: Board, draw?: () => number, temperature = 1) {
  const { session } = await loadModel(id)
  const n = board.size
  const start = performance.now()
  const features = board.features()
  const encoded = performance.now()
  const input = new ort.Tensor('float32', features, [1,10,n,n])
  const mask = features.subarray(n*n,2*n*n)
  try {
    const before = performance.now()
    const { logits } = await session.run({ features: input })
    const after = performance.now()
    try {
      if (logits.type !== 'float32' || logits.dims.length !== 2 ||
          logits.dims[0] !== 1 || logits.dims[1] !== n*n) throw Error('Unexpected actor output')
      const scores = logits.data as Float32Array
      const result = policy(scores, mask, 3, draw, temperature)
      const end = performance.now()
      return { ...result, logits: Array.from(scores), features: Array.from(features), mask: Array.from(mask),
        status: board.status(), timing: { forward: after-before, encode: encoded-start,
          postprocess: end-after, decision: end-start } }
    } finally { logits.dispose() }
  } finally { input.dispose() }
}
