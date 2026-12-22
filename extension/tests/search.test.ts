import test from 'node:test'
import assert from 'node:assert/strict'
import { Board } from '../src/native/board.ts'
import { Client } from '../src/native/client.ts'
import { policy, sampler } from '../src/native/policy.ts'
import { chooseRow, solve, verifySolution } from '../src/native/search.ts'

const stripes=[0,1,2,3].map(i=>Array(4).fill(i))
const empty={regions:stripes,queens:[]}
const job={solver:'classical',requestId:'x'}
const noModel={load:async()=>assert.fail('Unexpected load'),infer:async()=>assert.fail('Unexpected inference')}
const actor=(favored=-1)=>({
  load:async id=>id,
  infer:async (_id,board,draw,temperature)=>{
    const mask=Array.from(board.legalMask())
    const logits=Float32Array.from(mask,(_,i)=>i===favored ? 10 : 0)
    return {...policy(logits,mask,3,draw,temperature),mask,logits:Array.from(logits),
      timing:{encode:1,forward:2}}
  },
})

test('first MRV tie, ascending columns and failed branch restoration',async()=>{
  const result=await solve(empty,job,noModel)
  assert.deepEqual(result.decisions[0],{path:[],row:0,candidates:[0,1,2,3]})
  assert.ok(result.stats.backtracks>0 && result.stats.prunes>0)
  assert.deepEqual(result.finalQueens,[[0,1],[1,3],[2,0],[3,2]])
  assert.equal(result.stats.generated,result.stats.backtracks+4)
  assert.deepEqual(result.placements,(await solve({regions:stripes.toReversed(),queens:[]},job,noModel)).placements)
})

test('forward checking rejects each uncovered requirement independently',async()=>{
  const regions=[[0,1,1,1],[0,0,2,1],[0,2,2,2],[0,3,3,2]]
  for (const a of [1,5,10]) { // row only, column only, region only
    const input={regions,queens:[a]}
    const board=new Board(input)
    assert.equal(board.status(),'IN_PROGRESS')
    assert.equal(chooseRow(board),null)
    const result=await solve(input,job,noModel)
    assert.equal(result.status,'PROVEN_UNSOLVABLE')
    assert.equal(result.stats.prunes,1)
    assert.equal(result.stats.generated,0)
  }
})

test('all legal 4x4 stripe subsets agree with both independent completions',async()=>{
  const solutions=[[1,7,8,14],[2,4,11,13]]
  async function check(queens) {
    const input={regions:stripes,queens}
    const original=structuredClone(input)
    const possible=solutions.some(s=>queens.every(a=>s.includes(a)))
    for (const solver of ['classical','rl-hybrid','supervised-hybrid']) {
      const result=await solve(input,{...job,solver},solver==='classical'?noModel:actor())
      assert.equal(result.verified,possible)
      assert.deepEqual(input,original)
      if (possible) {
        const actions=result.placements.map(p=>p.action)
        assert.ok(actions.every(a=>!queens.includes(a)))
        assert.deepEqual(verifySolution(input,actions).finalQueens,result.finalQueens)
      } else assert.ok(['OBSERVABLE_DEAD_END','PROVEN_UNSOLVABLE'].includes(result.status))
    }
    for (const [a,legal] of new Board(input).legalMask().entries())
      if (legal && a>(queens.at(-1)??-1)) await check([...queens,a])
  }
  await check([])
})

test('hybrid filters globally masked ranking, evaluates forced nodes and records counters',async()=>{
  const result=await solve(empty,{...job,solver:'supervised-hybrid'},actor(2))
  assert.equal(result.placements[0].action,2)
  assert.deepEqual(result.decisions[0].candidates,[2,0,1,3])
  assert.equal(result.stats.evaluations,result.stats.expanded-result.stats.prunes)
  assert.equal(result.timing.inference,2*result.stats.evaluations)
  const outside=await solve(empty,{...job,solver:'rl-hybrid'},actor(11))
  assert.ok(outside.decisions[0].probabilities[11]>.9)
  assert.deepEqual(outside.decisions[0].candidates,[0,1,2,3])
})

test('live greedy tie, no rescue, no partial solution leakage, single step',async()=>{
  for (const solver of ['supervised-greedy','rl-greedy']) {
    const result=await solve(empty,{...job,solver},actor())
    assert.equal(result.status,'POLICY_DEAD_END')
    assert.equal(result.decisions[0].action,0)
    assert.deepEqual(result.placements,[])
    assert.deepEqual(result.finalQueens,[])
    const step=await solve(empty,{...job,solver},actor(),true)
    assert.equal(step.status,'ACTION_SELECTED')
    assert.equal(step.stats.evaluations,1)
    assert.equal(step.verified,false)
    const won=await solve({...empty,queens:[1,7,8]},{...job,solver},actor())
    assert.equal(won.status,'SOLVED')
    assert.deepEqual(won.placements.map(p=>p.action),[14])
    for (const [queens,status] of [[[0,6,13],'OBSERVABLE_DEAD_END'],[[1,7,8,14],'ALREADY_SOLVED']]) {
      const terminal=await solve({...empty,queens},{...job,solver},noModel)
      assert.equal(terminal.status,status)
      assert.equal(terminal.stats.evaluations,0)
    }
  }
})

test('sampled draws reproduce per episode, temperature and masked frequencies',async()=>{
  const sampled={...job,solver:'rl-sampled',options:{temperature:2,seed:0}}
  const run=async()=> (await solve(empty,sampled,actor(3))).decisions.map(d=>d.action)
  const first=await run()
  await solve(empty,{...sampled,options:{seed:4294967296}},actor())
  assert.deepEqual(await run(),first)
  const draw=sampler(123)
  let count=0
  for (let i=0;i<10000;i++) {
    const r=policy(Float32Array.of(0,100,Math.log(9)),[1,0,1],3,draw,2)
    assert.equal(r.probabilities[1],0)
    assert.ok(Math.abs(r.probabilities[2]-.75)<1e-6)
    count+=Number(r.action===2)
  }
  assert.ok(Math.abs(count/10000-.75)<.02)
  for (const options of [{seed:-1},{temperature:Infinity},{temperature:0},{seed:NaN},{seed:2**53}])
    assert.equal((await solve(empty,{...sampled,options},actor())).status,'INVALID_INPUT')
})

test('failed replay, bad input, missing model and limits never authorize a plan',async()=>{
  for (const actions of [[1],[1,1],[1,6],[16],[1,7,8,14,12]])
    assert.throws(()=>verifySolution(empty,actions))
  assert.equal((await solve({...empty,queens:[0,5]},job,noModel)).status,'INVALID_INPUT')
  assert.equal((await solve(empty,{...job,options:{expanded:NaN}},noModel)).status,'INVALID_INPUT')
  assert.equal((await solve(empty,{...job,solver:'rl-greedy'},noModel)).status,'MODEL_UNAVAILABLE')
  for (const options of [{expanded:1},{generated:0},{milliseconds:0},{evaluations:1}]) {
    const r=await solve(empty,{...job,solver:'rl-hybrid',options},actor())
    assert.equal(r.status,'BUDGET_EXHAUSTED')
    assert.equal(r.reason,Object.keys(options)[0])
    assert.deepEqual(r.placements,[])
    assert.equal(r.verified,false)
  }
})

test('client interrupts only the requested job, ignores late replies and disposes',async t=>{
  const workers=[]
  const prior=globalThis.Worker
  globalThis.Worker=class {
    constructor(){workers.push(this)}
    postMessage(data){this.data=data}
    terminate(){this.terminated=true}
  }
  t.after(()=>{globalThis.Worker=prior})
  const client=new Client()
  const first=client.solve(empty,job)
  const second=client.solve(empty,{...job,requestId:'y'})
  await assert.rejects(client.solve(empty,job),/Duplicate/)
  assert.equal(client.cancel('wrong'),false)
  client.cancel('x')
  assert.equal((await first).status,'CANCELLED')
  assert.equal(workers[0].terminated,true)
  workers[0].onmessage({data:{seq:2,result:'stale'}})
  assert.equal(client.size,1)
  client.dispose()
  assert.equal((await second).status,'CANCELLED')
  assert.equal(client.size,0)
  assert.equal(workers[1].terminated,true)
  await assert.rejects(client.solve(empty,job),/Disposed/)
})
