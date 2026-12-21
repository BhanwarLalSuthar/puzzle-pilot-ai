import test from 'node:test'
import assert from 'node:assert/strict'
import { Board } from '../src/native/board.ts'
import { policy, sampler } from '../src/native/policy.ts'

const rows = (n: number) => Array.from({length:n}, (_,i) => Array(n).fill(10*i))

test('validate structure, connectivity, placement, removal and row-major IDs', () => {
  for (const n of [3,9]) assert.throws(() => new Board({regions: rows(n), queens:[]}))
  for (const value of [-1, NaN, 1.2, true, 20]) {
    const regions = rows(4)
    regions[0][0] = value
    assert.throws(() => new Board({regions, queens:[]}))
  }
  const regions = rows(4)
  regions[0][0] = 10
  const board = new Board({regions, queens:[0,10]})
  assert.equal(board.encode(2,2),10)
  assert.deepEqual(board.decode(10),[2,2])
  for (const a of [-1,16,1.5,0,1,4,5,6,8,15]) assert.throws(() => board.place(a))
  assert.throws(() => board.encode(0,4))
  board.remove(10)
  assert.equal(board.legalMask()[6],0) // same region
  assert.throws(() => board.remove(10))
  board.remove(0)
  assert.equal(board.legalMask().reduce((x,y) => x+y),16)
})

test('schema 1 channels, neighbors, boundaries and relabeling at every size', () => {
  for (let n=4; n<=8; n++) {
    const regions = rows(n)
    const f = new Board({regions, queens:[0]}).features()
    assert.equal(f.length,10*n*n)
    for (let i=0; i<n*n; i++) {
      const r=Math.floor(i/n), c=i%n
      const expected = [i===0,r>0 && c>0 && i!==n+1,r===0,c===0,r===0,
        i!==0 && r<=1 && c<=1,true,true,c===0,c===n-1]
      expected.forEach((bit,k) => assert.equal(f[k*n*n+i],Number(bit)))
    }
    assert.deepEqual(f,new Board({regions:regions.reverse(),queens:[0]}).features())
  }
})

test('observable terminal statuses', () => {
  const board = new Board({regions:rows(4), queens:[1,7,8,14]})
  assert.equal(board.status(),'SOLVED')
  board.remove(14)
  assert.equal(board.status(),'IN_PROGRESS')
  assert.equal(new Board({regions:rows(4),queens:[0,6,13]}).status(),'DEAD_END')
})

test('stable legal softmax, deterministic ties, top-k and sentinel', () => {
  const scores = Float32Array.of(1e8,1000,1000,-1000)
  const result = policy(scores,[0,1,1,1],2)
  assert.equal(result.greedy,1)
  assert.equal(result.selectedProbability,0.5)
  assert.deepEqual(result.top,[1,2])
  assert.deepEqual(result.probabilities,[0,.5,.5,0])
  assert.equal(result.entropy,Math.log(2))
  assert.deepEqual(policy(scores,[0,0,0,0],3,()=>assert.fail()),{
    action:-1, greedy:-1, selectedProbability:0, probabilities:[0,0,0,0], entropy:0, top:[] })
  assert.throws(() => policy(Float32Array.of(NaN),[1]))
})

test('seeded row-major inverse CDF samples and action probabilities', () => {
  const a = sampler(42), b = sampler(42)
  let picked = 0
  for (let i=0; i<10000; i++) {
    const result = policy(Float32Array.of(0,99,Math.log(3)),[1,0,1],3,a)
    assert.equal(result.action,b()<result.probabilities[0] ? 0 : 2)
    assert.equal(result.selectedProbability,result.probabilities[result.action])
    picked += Number(result.action===2)
  }
  assert.ok(Math.abs(picked/10000-.75)<.02)
  assert.throws(() => sampler(0))
})
