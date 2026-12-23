import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { NativeRuntime, actor, reconstruct } from '../src/native/runtime.ts'
import { solve } from '../src/native/search.ts'
import { readiness } from '../src/core.ts'

const board = { regions: [0,1,2,3].map(i => Array(4).fill(i)), queens: [] }
const signal = new AbortController().signal

function harness(t) {
  const workers = [], requests = [], failures = []
  globalThis.Worker = class {
    constructor() { workers.push(this) }
    postMessage({seq, request}) {
      requests.push(request)
      this.reply = result => this.onmessage({data:{seq,result}})
      if (request.op === 'initialize') this.reply({ready:true})
    }
    terminate() { this.closed = true }
  }
  t.after(() => { delete globalThis.Worker })
  const runtime = new NativeRuntime(message => failures.push(message))
  return { runtime, workers, requests, failures }
}

test('native panel can initialize and play classical without HTTP or model assets', async t => {
  const { runtime, workers, requests } = harness(t)
  const network = t.mock.method(globalThis, 'fetch', () => { throw Error('network') })
  const service = await runtime.initialize(signal)
  assert.ok(readiness(service, {}, 'activated', 'classical', 'IDLE').ready)
  assert.equal(actor('classical'), undefined)
  const pending = runtime.solve(board, 'classical', signal)
  const result = await solve(board, requests.at(-1), {})
  workers[0].reply(result)
  assert.equal(runtime.verify(board, await pending).length, 4)
  assert.throws(() => runtime.verify(board, {...result, placements:result.placements.slice(1)}))
  assert.deepEqual(requests.map(r=>r.op), ['initialize','solve'])
  assert.equal(network.mock.callCount(),0)
  const manifest = JSON.parse(readFileSync('public/manifest.json'))
  assert.equal(manifest.host_permissions, undefined)
  assert.doesNotMatch(manifest.content_security_policy.extension_pages, /https?:/)
})

test('sampled decisions have private step seeds, no notes and no stale responses', async t => {
  const {runtime, workers, requests} = harness(t)
  await runtime.initialize(signal)
  const pending = runtime.decide({...board,notes:[3]}, 'rl-sampled', 3, signal)
  const request = requests.at(-1)
  assert.deepEqual(request.board,board)
  assert.equal(request.op,'decide')
  assert.equal(request.options.seed,45)
  workers[0].reply({...request,status:'ACTION_SELECTED',requestId:'old'})
  await assert.rejects(pending, e=>e.code==='STALE')
})

test('abort invalidates in-flight calls and sessions, explicit initialization recreates worker',async t=>{
  const {runtime, workers, failures} = harness(t)
  await runtime.initialize(signal)
  const load = runtime.load('RL-P2',signal)
  workers[0].reply({})
  await load
  assert.ok(runtime.ready('RL-P2'))
  const controller = new AbortController()
  const pending = runtime.solve(board,'rl-hybrid',controller.signal)
  controller.abort()
  await assert.rejects(pending,{name:'AbortError'})
  assert.ok(workers[0].closed)
  assert.ok(!runtime.ready('RL-P2'))
  await assert.rejects(runtime.check(signal), e=>e.code==='WORKER')
  await runtime.initialize(signal)
  workers[0].reply({})
  workers[1].onerror()
  assert.equal(failures.length,1)
  await assert.rejects(runtime.check(signal))
  await runtime.initialize(signal)
  runtime.dispose()
  assert.ok(workers[2].closed)
})

test('missing model and budget exhaustion are distinct and never switch solver', async t=>{
  const {runtime, workers, requests} = harness(t)
  await runtime.initialize(signal)
  const pending = runtime.load('V2-D',signal)
  workers[0].onmessage({data:{seq:2,error:'Cannot load V2-D.onnx'}})
  await assert.rejects(pending,e=>e.code==='MODEL')
  assert.ok(!runtime.ready('V2-D'))
  await runtime.initialize(signal)
  const search = runtime.solve(board,'rl-hybrid',signal)
  workers[1].reply({...requests.at(-1), status:'BUDGET_EXHAUSTED'})
  await assert.rejects(search,e=>e.code==='BUDGET_EXHAUSTED')
  assert.deepEqual(requests.map(r=>r.op),['initialize','load','initialize','solve'])
})

test('observation preserves row-major queens and visible notes',()=>{
  const bits = n => board.regions.map((row,r)=>row.map((_,c)=>4*r+c===n))
  const scan = {...board, grid:{size:4,cells:Array(16)},queens:bits(3),notes:bits(5)}
  assert.deepEqual(reconstruct(scan),{...board,size:4,queens:[3],notes:[5]})
  assert.throws(()=>reconstruct({...scan,notes:bits(3)}))
})
