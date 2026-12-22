import type { Request } from './diagnostic.worker.ts'

/** One bounded queue per diagnostic page. Cancel also interrupts CPU-bound work. */
export class Client {
  private worker?: Worker
  private seq = 0
  private pending = new Map<number, { resolve: (value: unknown) => void; reject: (e: Error) => void }>()

  constructor() { this.start() }

  private start() {
    const worker = new Worker(new URL('./diagnostic.worker.ts', import.meta.url), { type: 'module' })
    this.worker = worker
    worker.onerror = worker.onmessageerror = () => {
      if (this.worker === worker) this.cancel('Diagnostic worker failed')
    }
    worker.onmessage = ({ data }) => {
      if (this.worker !== worker) return
      const call = this.pending.get(data.seq)
      this.pending.delete(data.seq)
      if (data.error) call?.reject(Error(data.error))
      else call?.resolve(data.result)
    }
    return worker
  }

  cancel(reason = 'Canceled') {
    this.worker?.terminate()
    this.worker = undefined
    for (const call of this.pending.values()) call.reject(Error(reason))
    this.pending.clear()
  }

  request(message: Request) {
    return new Promise((resolve,reject)=>{
      if (this.pending.size >= 4) return reject(Error('Diagnostic queue full'))
      const worker = this.worker ?? this.start()
      const seq = ++this.seq
      worker.postMessage({seq,request:message}, message.op==='image' ? [message.bytes] : [])
      this.pending.set(seq,{resolve,reject})
    })
  }
}
