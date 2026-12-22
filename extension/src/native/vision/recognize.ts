import { Board } from '../board.ts'
import type { Raster } from './decode.ts'
import { gray, locate } from './geometry.ts'
import { boundaries, matrix, partition } from './regions.ts'
import { inspectCell } from './symbols.ts'

type Evidence = {
  symbols?: ReturnType<typeof inspectCell>[]
  edges?: ReturnType<typeof boundaries>
}
type Base = {
  width: number; height: number; evidence: Evidence; timing: Record<string,number>
}
export type Observation = Base & ({
  status: 'RECOGNIZED'; grid: ReturnType<typeof locate>; regions: number[][]
  queens: boolean[][]; notes: boolean[][]
} | { status: 'REJECTED'; reason: string })

export function toBoard({regions,queens}: Extract<Observation,{status:'RECOGNIZED'}>) {
  return new Board({regions,queens:queens.flat().flatMap((q,i)=>q ? [i] : [])})
}

/** Only opaque pixels enter. All settings are constants in this module tree. */
export function recognize(image: Raster): Observation {
  const start=performance.now()
  const {width,height}=image
  const evidence: Evidence={}, timing:Record<string,number>={}
  const base={width,height,evidence,timing}
  let stage='localization', last=start
  const finish=()=>{
    const now=performance.now()
    timing[stage]=now-last
    timing.recognition=now-start
    last=now
  }
  try {
    const mono=gray(image), grid=locate(mono)
    finish()
    stage='symbols'
    const symbols=evidence.symbols=grid.cells.map(cell=>inspectCell(image,cell))
    finish()
    stage='regions'
    const edges=evidence.edges=boundaries(mono,grid.cells,symbols.map(s=>s.background),grid.size)
    const regions=partition(grid.size,edges)
    finish()
    stage='validation'
    if (symbols.some(s=>s.symbol==='UNKNOWN')) throw Error('Uncertain symbol')
    const queens=matrix(symbols.map(s=>s.symbol==='QUEEN'),grid.size)
    const notes=matrix(symbols.map(s=>s.symbol==='NOTE'),grid.size)
    const result={...base,status:'RECOGNIZED' as const,grid,regions,queens,notes}
    toBoard(result)
    finish()
    return result
  } catch (error) {
    finish()
    return {...base,status:'REJECTED',reason:error instanceof Error ? error.message : String(error)}
  }
}
