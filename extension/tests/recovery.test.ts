import assert from 'node:assert/strict'
import test from 'node:test'
import { capabilities, ServiceError } from '../src/api.ts'
import { watchWorker } from '../src/adapter.ts'
import { dispatch } from '../src/controls.ts'
import {
  captureError, captureWait, CaptureDenied, checking, readiness, sameDocument, transient,
} from '../src/core.ts'

const page = { windowId: 1, tabId: 7, documentId: 'original' }
const service = { connection: 'Connected', vision: 'available', modes: ['classical'] }

test('a verified capture cannot substitute for any other readiness check', () => {
  const ready = (server, doc, grant, mode = 'classical', state = 'IDLE') =>
    readiness(server, doc, grant, mode, state).ready
  assert.ok(ready(service, page, 'unknown'))
  assert.ok(ready(service, page, 'activated', 'classical', 'PAUSED'))
  assert.ok(!ready(service, page, 'denied', 'classical', 'STOPPED'))
  assert.ok(!ready(service, page, 'verified', 'rl-greedy'))
  assert.ok(!ready(service, page, 'verified', 'classical', 'EXECUTING'))
  assert.ok(!ready(service, undefined, 'verified'))
  assert.ok(!ready(checking, page, 'verified'))
  assert.ok(!ready({ ...service, vision: 'unavailable' }, page, 'verified'))
})

test('capture denial is distinct from quota and renderer failures', () => {
  assert.ok(captureError("Either the '<all_urls>' or 'activeTab' permission is required.") instanceof CaptureDenied)
  assert.match(captureError('MAX_CAPTURE_VISIBLE_TAB_CALLS_PER_SECOND').message, /limit/)
  assert.ok(!(captureError('view gone') instanceof CaptureDenied))
  assert.equal(captureWait(30, 30), 540)
  assert.equal(captureWait(30, 520), 50)
  assert.equal(captureWait(30, 640), 0)
})

test('tab, window and main frame must all match on resume', () => {
  assert.ok(sameDocument(page, { ...page }))
  for (const change of [{ tabId: 8 }, { windowId: 2 }, { documentId: 'replacement' }])
    assert.ok(!sameDocument(page, { ...page, ...change }))
})

test('recapture applies to temporary observation failures only', () => {
  for (const code of ['SYMBOL_UNCERTAIN', 'BOARD_NOT_FOUND', 'OBSTRUCTED_BOARD'])
    assert.ok(transient(code))
  for (const code of ['INVALID_QUEEN_STATE', 'INVALID_REGION_STRUCTURE', 'UNKNOWN', 'DEAD_END'])
    assert.ok(!transient(code))
})

test('reconnect reports actual model availability and never chooses a replacement', async (t) => {
  const signal = new AbortController().signal
  const response = {
    api_version: 'v1', vision_available: true, operations: ['solve', 'observe', 'step'],
    image_formats: ['image/png'], solvers: { classical: true, 'rl-greedy': true },
    models: { 'RL-P2': { available: false } },
  }
  const request = t.mock.method(globalThis, 'fetch', async () => { throw Error('offline') })
  await assert.rejects(capabilities(8000, signal), (e) =>
    e instanceof ServiceError && e.service.connection === 'Offline')
  request.mock.mockImplementation(async () => Response.json(response))
  assert.deepEqual((await capabilities(8000, signal)).modes, ['classical'])
  response.models['RL-P2'].available = true
  assert.deepEqual((await capabilities(8000, signal)).modes, ['classical', 'rl-greedy'])
  response.api_version = 'v2'
  await assert.rejects(capabilities(8000, signal), /Incompatible/)
})

test('an aborted request discards even a transport that resolves late', async (t) => {
  let deliver
  let requestSignal
  t.mock.method(globalThis, 'fetch', (_, options) => {
    requestSignal = options.signal
    return new Promise(resolve => { deliver = resolve })
  })
  const controller = new AbortController()
  const pending = capabilities(8000, controller.signal)
  controller.abort()
  assert.ok(requestSignal.aborted)
  deliver(Response.json({ api_version: 'v1' }))
  await assert.rejects(pending, { name: 'AbortError' })
})

test('changed worker generation blocks placement even before disconnect notification', async (t) => {
  let disconnect
  let generation = 'first'
  const port = {
    onMessage: { addListener: fn => fn(generation) },
    onDisconnect: { addListener: fn => { disconnect = fn } },
    disconnect: () => {},
  }
  globalThis.chrome = { runtime: { connect: () => port, sendMessage: async () => generation } }
  t.after(() => { delete globalThis.chrome })
  const controller = new AbortController()
  let reason
  const guard = await watchWorker(controller.signal, value => { reason = value })
  await guard()
  generation = 'second'
  await assert.rejects(guard(), /worker stopped/)
  disconnect()
  assert.match(reason, /worker stopped/)
  controller.abort()
})

test('reusable command checks block stale, busy and terminal writes', () => {
  let view = { puzzle: 'local', revision: 3, layout: 'A', solved: false, busy: false, dialog: false }
  let calls = 0
  const controls = {
    inspect: () => ({ ...view }),
    place: () => { calls++; view.revision++ },
  }
  const command = { kind: 'place', before: dispatch(controls, { kind: 'read' }), target: {} }
  dispatch(controls, command)
  assert.throws(() => dispatch(controls, command))
  for (const change of [{ busy: true }, { solved: true }, { dialog: true }]) {
    view = { ...command.before, ...change }
    assert.throws(() => dispatch(controls, { ...command, before: view }))
  }
  assert.equal(calls, 1)
})
