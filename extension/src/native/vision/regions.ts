import { luma, median, round, type Cell, type Gray } from './geometry.ts'
import type { RGB } from './symbols.ts'

/** sRGB to D65 Lab. Only differences are used, so a,b need no +128 bias. */
export function lab(rgb: RGB) {
  const [r,g,b]=rgb.map(v=>v/255).map(x=>x<=.04045 ? x/12.92 : ((x+.055)/1.055)**2.4)
  const f=(v:number)=>v>(6/29)**3 ? Math.cbrt(v) : v*841/108+4/29
  const x=f((.4124564*r+.3575761*g+.1804375*b)/.95047)
  const y=f(.2126729*r+.7151522*g+.072175*b)
  const z=f((.0193339*r+.119192*g+.9503041*b)/1.08883)
  return [116*y-16,500*(x-y),200*(y-z)]
}

export function classify(support:number, delta:number, contrast:number) {
  if (support>=.88) return true
  if (support<=.12 && delta<=39 && contrast>=.08 && contrast<1-.41) return false
  return null
}

export function boundaries({width,data}:Gray, cells: Cell[], backgrounds: RGB[], n:number) {
  const colors=backgrounds.map(lab), levels=backgrounds.map(rgb=>luma(...rgb))
  const edges=[]
  for (const [a,c] of cells.entries()) for (const step of [1,n]) {
    const b=a+step, vertical=step===1
    if (b>=n*n || (vertical && b%n===0)) continue
    const x=round(vertical ? c.right : c.bottom)
    const start=vertical ? c.top : c.left, end=vertical ? c.bottom : c.right
    const pitch=end-start, trim=.24*pitch
    const level=Math.max(1,Math.min(levels[a],levels[b]))
    function strip(radius:number) {
      const minima=[]
      let count=0
      for (let i=round(start+trim);i<round(end-trim);i++) {
        let low=255
        for (let j=x-radius;j<x+radius;j++) {
          const value=data[vertical ? i*width+j : j*width+i]
          low=Math.min(low,value)
          if (value<.41*level) count++
        }
        minima.push(low)
      }
      return { support:minima.filter(v=>v<.41*level).length/minima.length,
        thickness:count/minima.length/pitch, contrast:1-median(minima)/level }
    }
    const edge=strip(Math.max(2,round(.018*pitch)))
    if (!edge.support && edge.contrast<.08)
      edge.contrast=strip(Math.max(4,round(.055*pitch))).contrast
    const delta=Math.hypot(...colors[a].map((v,i)=>v-colors[b][i]))
    edges.push({ a,b,...edge,delta,separate:classify(edge.support,delta,edge.contrast) })
  }
  return edges
}

export function matrix<T>(items:T[], n:number) {
  return Array.from({length:n},(_,i)=>items.slice(i*n,(i+1)*n))
}

export function partition(n:number, edges:{a:number;b:number;separate:boolean|null}[]) {
  const graph=Array.from({length:n*n},():number[]=>[])
  for (const {a,b,separate} of edges) {
    if (separate===null) throw Error('Ambiguous separator')
    if (!separate) {
      graph[a].push(b)
      graph[b].push(a)
    }
  }
  const ids=new Array<number>(n*n).fill(-1)
  let count=0
  for (let root=0;root<ids.length;root++) {
    if (ids[root]>=0) continue
    const stack=[root]
    ids[root]=count++
    while (stack.length) for (const b of graph[stack.pop()!]) {
      if (ids[b]<0) {
        ids[b]=ids[root]
        stack.push(b)
      }
    }
  }
  if (edges.some(e=>e.separate && ids[e.a]===ids[e.b])) throw Error('Contradictory divider')
  if (count!==n) throw Error('Invalid region count')
  return matrix(ids,n)
}
