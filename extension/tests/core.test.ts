import assert from 'node:assert/strict'
import test from 'node:test'
import {
  active,
  allowed,
  cssPoint,
  expected,
  position,
  supported,
  transitions,
  verify,
} from '../src/core.ts'

test('only local Play roots qualify', () => {
  for (const host of ['localhost', '127.0.0.1'])
    for (const port of [5173, 5174, 5175])
      assert.ok(supported('http://' + host + ':' + port + '/?size=6#play'))
  for (const url of [
    'http://127.0.0.1:5173/#lab',
    'http://localhost:8000/',
    'http://127.0.0.1.example:5173/',
    'http://localhost:5173/test',
    'https://localhost:5173/',
    'http://user@localhost:5173/',
  ])
    assert.equal(supported(url), false)
})
test('execution cannot bypass checks or restart itself', () => {
  for (const state of Object.keys(transitions)) {
    assert.equal(allowed(state, 'EXECUTING'), state === 'VERIFYING')
    if (active(state)) {
      assert.ok(!allowed(state, 'CHECKING_PAGE'))
      for (const stop of ['PAUSED', 'USER_CONTROL', 'STOPPED', 'ERROR', 'REJECTED'])
        assert.ok(allowed(state, stop))
    } else assert.ok(allowed(state, 'CHECKING_PAGE'))
  }
  assert.ok(!allowed('STOPPED', 'CAPTURING'))
  assert.ok(!allowed('PAUSED', 'VERIFYING'))
})
test('measured independent axes including zoom and fractional scaling', () => {
  assert.deepEqual(cssPoint([200, 300], [1600, 900], [1280, 717]), [160, 239])
  assert.throws(() => cssPoint([0, 310], [100, 100], [100, 100]))
  assert.throws(() => cssPoint([100, 50], [200, 100], [0, 100]))
})
const board = {
  size: 4,
  regions: [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [2, 2, 2, 2],
    [3, 3, 3, 3],
  ],
  queens: [7],
  notes: [1, 2],
}
test('only the targeted note disappears and no toggle may repeat', () => {
  const placed = expected(board, 1)
  assert.deepEqual(placed.queens, [1, 7])
  assert.deepEqual(placed.notes, [2])
  assert.deepEqual(board.notes, [1, 2])
  assert.throws(() => expected(placed, 1))
  assert.throws(() => expected(placed, 16))
  for (const change of [{ queens: [1] }, { queens: [1, 8] }, { regions: [] }, { notes: [] }])
    assert.throws(() => verify(placed, { ...placed, ...change }))
})
test('malformed or uncertain observations cannot authorize a move', () => {
  const v = {
    api_version: 'v1',
    recognition_status: 'RECOGNIZED',
    size: 4,
    regions: board.regions,
    existing_queens: [[1, 3]],
    notes: [
      [0, 1],
      [0, 2],
    ],
    cells: Array.from({ length: 16 }, (_, i) => ({ row: i >> 2, col: i % 4 })),
  }
  assert.deepEqual(position(v), board)
  for (const change of [
    { recognition_status: 'SYMBOL_UNCERTAIN' },
    { cells: [] },
    { existing_queens: [[0, 2]] },
    { regions: [[0]] },
    { size: 5 },
    { notes: [[5, 2]] },
  ])
    assert.throws(() => position({ ...v, ...change }))
})
