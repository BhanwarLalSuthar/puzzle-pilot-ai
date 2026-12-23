import type { Request, SearchImage } from './diagnostic.worker.ts'
import { outcome, type Job, type Result, type Stage } from './search.ts'
import type { Position } from './board.ts'
import type { Observation } from './vision/recognize.ts'

type Pending = {
  request:Request; start:number; progress?:(stage:Stage)=>void
  resolve:(value:unknown)=>void; reject:(error:Error)=>void
}

/** Dispatch only the head so a hard interrupt never destroys another caller's work. */
export class Client {
  private worker?:Worker
  private seq=0
  private pending=new Map<number,Pending>()
  private closed=false

  private failed?: (reason:string)=>void
  constructor(failed?: (reason:string)=>void) { this.failed=failed; this.start() }

  get alive() { return !!this.worker }

  get size() { return this.pending.size }

  private start() {
    const worker=new Worker(new URL('./diagnostic.worker.ts',import.meta.url),{type:'module'})
    this.worker=worker
    worker.onerror=worker.onmessageerror=()=>{
      if (this.worker===worker) {
        const reason='Local worker stopped. Review Play and resume.'
        this.stop(reason)
        this.failed?.(reason)
      }
    }
    worker.onmessage=({data})=>{
      if (this.worker!==worker) return
      if (data?.seq!==this.pending.keys().next().value) return
      const call=this.pending.get(data.seq)
      if (!call) return
      if (data.stage) { call.progress?.(data.stage); return }
      this.pending.delete(data.seq)
      if (data.error) call.reject(Error(data.error))
      else call.resolve(data.result)
      this.dispatch()
    }
    return worker
  }

  private dispatch() {
    const next=this.pending.entries().next().value
    if (!next) return
    const [seq,call]=next, request=call.request
    try {
      const worker=this.worker ?? this.start()
      worker.postMessage({seq,request,progress:!!call.progress},
        'bytes' in request ? [request.bytes] : [])
    } catch (error) {
      this.pending.delete(seq)
      call.reject(Error(String(error)))
      this.dispatch()
    }
  }

  private interrupt(seq:number, call:Pending, reason?:string) {
    this.pending.delete(seq)
    if ('solver' in call.request) {
      const result=outcome(call.request,reason ? 'ERROR' : 'CANCELLED',reason ?? 'Cancelled')
      result.timing.total=performance.now()-call.start
      call.resolve(result)
    } else call.reject(Error(reason ?? 'Canceled'))
  }

  cancel(requestId?:string) {
    if (requestId===undefined) { this.stop(); return true }
    for (const [seq,call] of this.pending) {
      if (!('requestId' in call.request) || call.request.requestId!==requestId) continue
      const active=seq===this.pending.keys().next().value
      this.interrupt(seq,call)
      if (active) {
        this.worker?.terminate()
        this.worker=undefined
        this.dispatch()
      }
      return true
    }
    return false
  }

  stop(reason?:string) {
    this.worker?.terminate()
    this.worker=undefined
    for (const [seq,call] of this.pending) this.interrupt(seq,call,reason)
  }

  dispose() { this.closed=true; this.stop() }

  request(request:Request, progress?:(stage:Stage)=>void) {
    return new Promise<unknown>((resolve,reject)=>{
      if (this.closed) return reject(Error('Disposed'))
      if (this.size>=4) return reject(Error('Diagnostic queue full'))
      if ('requestId' in request && [...this.pending.values()].some(({request:r})=>
        'requestId' in r && r.requestId===request.requestId)) return reject(Error('Duplicate request ID'))
      this.pending.set(++this.seq,{request,resolve,reject,progress,start:performance.now()})
      if (this.size===1) this.dispatch()
    })
  }

  recognize(bytes:ArrayBuffer) {
    return this.request({op:'recognize',bytes}) as Promise<Observation>
  }
  solve(board:Position,job:Job) {
    return this.request({...job,op:'solve',board}) as Promise<Result>
  }
  decide(board:Position,job:Job) {
    return this.request({...job,op:'decide',board}) as Promise<Result>
  }
  solveImage(bytes:ArrayBuffer,job:Job,preview=false) {
    return this.request({...job,op:'solveImage',bytes,preview}) as Promise<SearchImage>
  }
}
