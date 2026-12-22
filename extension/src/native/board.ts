/** Structured observations only. Queens are zero-based row-major action IDs. */
export type Position = { regions: number[][]; queens: number[] }

export class Board {
  readonly size: number
  readonly regions: readonly number[]
  private readonly occupied = new Set<number>()

  constructor({ regions, queens }: Position) {
    const n = this.size = regions.length
    if (!Array.isArray(regions) || n < 4 || n > 8 ||
        regions.some(row => !Array.isArray(row) || row.length !== n) ||
        !Array.isArray(queens)) throw Error('Expected a square 4–8 board and queen IDs')
    this.regions = Object.freeze(regions.flat())
    if (this.regions.length !== n*n || this.regions.some(id => !Number.isSafeInteger(id) || id < 0))
      throw Error('Invalid region ID')
    const seen = new Set<number>()
    const visited = new Set<number>()
    for (const [start, id] of this.regions.entries()) {
      if (visited.has(start)) continue
      if (seen.has(id)) throw Error('Disconnected region')
      seen.add(id)
      const pending = [start]
      while (pending.length) {
        const i = pending.pop()!
        if (visited.has(i)) continue
        visited.add(i)
        for (const j of this.neighbors(i, false))
          if (this.regions[j] === id) pending.push(j)
      }
    }
    if (seen.size !== n) throw Error('Wrong number of regions')
    for (const action of queens) this.place(action)
  }

  encode(row: number, col: number) {
    if (![row, col].every(v => Number.isInteger(v) && v >= 0 && v < this.size))
      throw Error('Invalid coordinate')
    return row*this.size + col
  }

  decode(action: number): [number, number] {
    if (!Number.isInteger(action) || action < 0 || action >= this.size**2) throw Error('Invalid action')
    return [Math.floor(action/this.size), action%this.size]
  }

  private neighbors(i: number, diagonal: boolean) {
    const [r,c] = this.decode(i)
    const ids: number[] = []
    for (let y = Math.max(0,r-1); y <= Math.min(this.size-1,r+1); ++y)
      for (let x = Math.max(0,c-1); x <= Math.min(this.size-1,c+1); ++x)
        if ((y !== r || x !== c) && (diagonal || y === r || x === c)) ids.push(y*this.size+x)
    return ids
  }

  place(action: number) {
    this.decode(action)
    if (!this.legalMask()[action]) throw Error('Illegal placement')
    this.occupied.add(action)
  }

  remove(action: number) {
    this.decode(action)
    if (!this.occupied.delete(action)) throw Error('No queen to remove')
  }

  queenIds() {
    return Array.from(this.occupied).sort((a,b)=>a-b)
  }

  legalMask() {
    const n = this.size
    const mask = new Uint8Array(n*n).fill(1)
    for (const q of this.occupied) {
      const [r,c] = this.decode(q)
      for (let i=0; i<n*n; i++)
        if (Math.floor(i/n) === r || i%n === c || this.regions[i] === this.regions[q]) mask[i] = 0
      for (const i of this.neighbors(q, true)) mask[i] = 0
    }
    return mask
  }

  status() {
    if (this.occupied.size === this.size) return 'SOLVED'
    return this.legalMask().includes(1) ? 'IN_PROGRESS' : 'DEAD_END'
  }

  /** Schema 1, contiguous [1,10,N,N]. Edges count as region boundaries. */
  features() {
    const n = this.size, cells = n*n
    const data = new Float32Array(10*cells)
    data.set(this.legalMask(), cells)
    for (const q of this.occupied) {
      data[q] = 1
      for (const i of this.neighbors(q, true)) data[5*cells+i] = 1
      const [r,c] = this.decode(q)
      data.fill(1, 2*cells+r*n, 2*cells+(r+1)*n)
      for (let y=0; y<n; y++) data[3*cells+y*n+c] = 1
      for (let i=0; i<cells; i++)
        if (this.regions[i] === this.regions[q]) data[4*cells+i] = 1
    }
    for (const [i,id] of this.regions.entries()) {
      data[6*cells+i] = Number(this.regions[i-n] !== id)
      data[7*cells+i] = Number(this.regions[i+n] !== id)
      data[8*cells+i] = Number(i%n === 0 || this.regions[i-1] !== id)
      data[9*cells+i] = Number(i%n === n-1 || this.regions[i+1] !== id)
    }
    return data
  }
}
