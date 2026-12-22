import type { Raster } from './decode.ts'
import { luma, median, round, type Rect } from './geometry.ts'
import { crown, mark } from './templates.ts'

export type RGB = [number,number,number]

// Evaluate just the middle 32×32 of a 48×48 area-resampled tile.
// Coordinates are integer multiples of 1/48 source pixel.
function weights(start: number, end: number) {
  const size=end-start
  return Array.from({length:32},(_,i)=>{
    const low=(i+8)*size, high=low+size
    const pairs: [number,number][]=[]
    for (let j=Math.floor(low/48); j*48<high; j++) {
      pairs.push([start+j,Math.min(high,(j+1)*48)-Math.max(low,j*48)])
    }
    return pairs
  })
}

function patch({width,data}: Raster, rect: Rect) {
  const x=round(rect.left), y=round(rect.top), r=round(rect.right), b=round(rect.bottom)
  const xs=weights(x,r), ys=weights(y,b), area=(r-x)*(b-y)
  const pixels:RGB[]=[], levels:number[]=[]
  for (const rows of ys) for (const cols of xs) {
    let red=0, green=0, blue=0
    for (const [row,h] of rows) for (const [col,w] of cols) {
      const i=4*(row*width+col)
      red+=h*w*data[i]
      green+=h*w*data[i+1]
      blue+=h*w*data[i+2]
    }
    const rgb:RGB=[round(red/area),round(green/area),round(blue/area)]
    pixels.push(rgb)
    levels.push(luma(...rgb))
  }
  return {pixels,levels}
}

// Binary TM_CCORR_NORMED over all 25 translations, without mean subtraction.
export function correlation(mask: Uint8Array, rows: number[]) {
  let best=0
  for (let y=0;y<=4;y++) for (let x=0;x<=4;x++) {
    let hits=0, energy=0, target=0
    for (let j=0;j<28;j++) for (let i=0;i<28;i++) {
      const bit=rows[j]>>i&1, pixel=mask[(y+j)*32+x+i]
      hits+=pixel*bit
      energy+=pixel
      target+=bit
    }
    if (energy) best=Math.max(best,hits/Math.sqrt(energy*target))
  }
  return best
}

export function inspectCell(image: Raster, cell: Rect) {
  const {pixels,levels}=patch(image,cell)
  const level=[...levels].sort((a,b)=>a-b)[Math.floor(.7*levels.length)]
  const samples=pixels.filter((_,i)=>Math.abs(levels[i]-level)<=4)
  const background=[0,1,2].map(k=>Math.floor(median(samples.map(p=>p[k])))) as RGB
  const mask=Uint8Array.from(levels,v=>Number(v<.62*level))
  let count=0, center=0, deviation=0, queen=0, note=0
  for (let y=2;y<30;y++) for (let x=2;x<30;x++) {
    const i=y*32+x
    count+=mask[i]
    if (y>=13 && y<19 && x>=13 && x<19) center+=mask[i]
    deviation=Math.max(deviation,Math.abs(levels[i]-level))
  }
  const area=count/48**2
  let symbol: 'EMPTY'|'QUEEN'|'NOTE'|'UNKNOWN'='UNKNOWN'
  if (level>=105) {
    if (!count && deviation<=32) symbol='EMPTY'
    else if (center) {
      queen=correlation(mask,crown)
      note=correlation(mask,mark)
      if (area>=.105 && area<=.19 && queen>=.8) symbol='QUEEN'
      else if (area>=.008 && area<=.032 && note>=.72) symbol='NOTE'
    }
  }
  return { symbol, background, area, queen, note, center:center/36, level, deviation }
}
