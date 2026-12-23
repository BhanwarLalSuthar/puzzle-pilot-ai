import test from 'node:test'
import assert from 'node:assert/strict'
import { Client } from '../src/native/client.ts'
import { dimensions, header, maxBytes } from '../src/native/vision/decode.ts'
import { gray, luma, round, subdivide } from '../src/native/vision/geometry.ts'
import { classify, lab, partition } from '../src/native/vision/regions.ts'
import { inspectCell } from '../src/native/vision/symbols.ts'
import { crown, mark } from '../src/native/vision/templates.ts'
import { recognize, toBoard } from '../src/native/vision/recognize.ts'

test('bound encoded size and dimensions before backend allocation',()=>{
  for (const bytes of [new ArrayBuffer(0),new ArrayBuffer(maxBytes+1),
    Uint8Array.of(255,216,255,192,0,42,255,217).buffer, new ArrayBuffer(64)])
    assert.throws(()=>header(bytes))
  for (const [w,h] of [[4097,1],[3000,3000],[0,100],[1.5,3]])
    assert.throws(()=>dimensions(w,h))
  assert.throws(()=>gray({width:2,height:1,data:new Uint8ClampedArray(4)}))
  assert.throws(()=>gray({width:1,height:1,data:new Uint8ClampedArray(4)}))
})

test('RGB channel order, D65 white, ties to even and fractional centers',()=>{
  assert.deepEqual([luma(255,0,0),luma(0,255,0),luma(0,0,255)],[76,150,29])
  assert.deepEqual(lab([255,255,255]).map(x=>Math.abs(Math.round(x))),[100,0,0])
  assert.deepEqual([.5,1.5,2.5,3.5].map(round),[0,2,2,4])
  const cells=subdivide({left:5,top:1,right:206,bottom:202},4)
  assert.equal(cells[1].left,cells[0].right)
  assert.equal(cells[4].y,76.375)
})

test('refuse weak, inconsistent and disconnected boundaries',()=>{
  assert.equal(classify(.88,0,.9),true)
  assert.equal(classify(.12,39,.08),false)
  assert.equal(classify(.13,5,.3),null)
  assert.equal(classify(0,40,.3),null)
  const edges=[{a:0,b:1,separate:false},{a:2,b:3,separate:false}]
  assert.deepEqual(partition(2,edges),[[0,0],[1,1]])
  assert.throws(()=>partition(2,edges.slice(1)))
  assert.throws(()=>partition(2,[...edges,{a:1,b:3,separate:false},{a:0,b:2,separate:true}]),
    /Contradictory/)
  assert.throws(()=>partition(2,[...edges,{a:0,b:2,separate:null}]))
})

test('classify both templates, empty and uncertain ink',()=>{
  for (const [rows,expected] of [[crown,'QUEEN'],[mark,'NOTE'],[[],'EMPTY'],[[1],'UNKNOWN']] as const) {
    const data=new Uint8ClampedArray(48*48*4).fill(255)
    rows.forEach((row,y)=>{
      for (let x=0;x<28;x++) if ((row>>x)&1) {
        const i=((y+10)*48+10+x)*4
        data.fill(0,i,i+3)
      }
    })
    const result=inspectCell({width:48,height:48,data},{left:0,top:0,right:48,bottom:48})
    assert.equal(result.symbol,expected)
  }
})

test('pixel boundary ignores unrelated labels, rejects missing frames and excludes notes',()=>{
  const data=new Uint8ClampedArray(256*256*4).fill(255)
  const image={width:256,height:256,data,size:6,regions:[],seed:1}
  assert.equal(recognize(image).status,'REJECTED')
  for (let x=29;x<227;x++) for (let y=29;y<227;y++) {
    const frame=x<32 || x>=224 || y<32 || y>=224
    const ink=frame || (y-32)%48<2 ? 20 : (x-32)%48===0 ? 170 : 240
    const i=4*(y*256+x)
    data.fill(ink,i,i+3)
  }
  const result=recognize(image)
  assert.equal(result.status,'RECOGNIZED')
  if (result.status==='RECOGNIZED') {
    assert.equal(result.grid.size,4)
    result.notes[0][0]=true
    assert.equal(toBoard(result).legalMask()[0],1)
  }
})

test('cancel releases worker, bounds queue, ignores stale replies and restarts',async t=>{
  const workers:Worker[]=[]
  class Fake {
    constructor(){workers.push(this as unknown as Worker)}
    postMessage(){}
    terminate(){this.closed=true}
    closed=false
  }
  const previous=globalThis.Worker
  globalThis.Worker=Fake as unknown as typeof Worker
  t.after(()=>{globalThis.Worker=previous})
  const client=new Client()
  const call=()=>client.request({op:'load',id:'V2-D'})
  const pending=Array.from({length:4},call)
  await assert.rejects(call(),/queue full/)
  client.cancel()
  assert.ok((await Promise.allSettled(pending)).every(r=>r.status==='rejected'))
  assert.ok((workers[0] as unknown as Fake).closed)
  const next=call()
  for (const [i,w] of workers.entries()) w.onmessage!(new MessageEvent('message',{data:{seq:5,result:i}}))
  assert.equal(await next,1)
  const last=call()
  workers[1].onmessageerror!(new MessageEvent('messageerror'))
  await assert.rejects(last,/worker stopped/)
})
