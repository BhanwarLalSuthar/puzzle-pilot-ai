import { dimensions, type Raster } from './decode.ts'

export type Rect = { left: number; top: number; right: number; bottom: number }
export type Cell = Rect & { x: number; y: number }
export type Gray = { width: number; height: number; data: Uint8Array }

export function round(x: number) {
  const a = Math.floor(x)
  return x-a === .5 ? a + a%2 : Math.round(x)
}

export function median(values: number[]) {
  values.sort((a,b) => a-b)
  const i = values.length >> 1
  return (values[i] + values[(values.length-1)>>1])/2
}

export function luma(r: number, g: number, b: number) {
  return (9798*r + 19235*g + 3735*b + 16384) >> 15
}

export function gray({width,height,data}: Raster): Gray {
  dimensions(width,height)
  if (!(data instanceof Uint8ClampedArray) || data.length !== width*height*4)
    throw Error('Invalid RGBA buffer')
  const pixels = new Uint8Array(width*height)
  for (let i=0,j=0; i<pixels.length; i++,j+=4) {
    if (data[j+3] !== 255) throw Error('Transparent capture')
    pixels[i] = luma(data[j],data[j+1],data[j+2])
  }
  return { width, height, data: pixels }
}

// Flood horizontal runs with 8-connectivity. Span envelopes include holes inside
// the frame. The four median profiles and pitch tests still have to pass.
function frames({width:w,height:h,data}: Gray) {
  const hist = new Uint32Array(256)
  for (let i=0; i<data.length; i++) hist[data[i]]++
  const peak = hist.findIndex(v => v > data.length*.002)
  const levels = new Set([90])
  if (peak >= 0) levels.add(Math.min(120,peak+4))
  const mask = new Uint8Array(data.length)
  const lo = new Int32Array(h), hi = new Int32Array(h)
  const boxes: Rect[] = []
  const stack: number[] = []
  let clipped = false
  for (const level of [...levels].sort((a,b) => b-a)) {
    for (let i=0; i<data.length; i++) mask[i] = Number(data[i] <= level)
    for (let start=0; start<data.length; start++) {
      if (!mask[start]) continue
      const top=Math.floor(start/w)
      let left=w, right=0, bottom=top
      stack.push(start)
      while (stack.length) {
        const p = stack.pop()!
        if (!mask[p]) continue
        const y = Math.floor(p/w), row = y*w
        let a=p, b=p+1
        while (a>row && mask[a-1]) a--
        while (b<row+w && mask[b]) b++
        mask.fill(0,a,b)
        if (y >= bottom) {
          lo[y]=a
          hi[y]=b
          bottom=y+1
        } else {
          lo[y]=Math.min(a,lo[y])
          hi[y]=Math.max(b,hi[y])
        }
        left=Math.min(left,a-row)
        right=Math.max(right,b-row)
        for (let d=-w; d<=w; d+=2*w) {
          if (row+d<0 || row+d>=data.length) continue
          let hit=false
          for (let j=Math.max(row,a-1)+d; j<Math.min(row+w,b+1)+d; j++) {
            if (!hit && mask[j]) stack.push(j)
            hit=!!mask[j]
          }
        }
      }
      const a=right-left, b=bottom-top
      if (Math.min(a,b)<Math.min(w,h)*.17) continue
      if (!left || !top || right===w || bottom===h) {
        clipped ||= Math.max(a,b)/Math.min(a,b)<1.6 && a<w && b<h
        continue
      }
      if (Math.abs(a-b)>.018*Math.max(a,b)) continue
      let area=0
      for (let y=top; y<bottom; y++) area+=hi[y]-lo[y]
      if (area<.95*a*b || boxes.some(r => Math.max(Math.abs(r.left-left),Math.abs(r.top-top),
        Math.abs(r.right-r.left-a),Math.abs(r.bottom-r.top-b))<.025*a)) continue
      boxes.push({left,right,top,bottom})
    }
  }
  return {boxes,clipped}
}

function inset(data: Uint8Array, origin: number, step: number, inward: number, length: number) {
  const margin=Math.max(1,round(length*.08))
  const profile=Array.from({length:Math.max(4,round(length*.04))},(_,i)=>{
    const strip=[]
    for (let j=margin; j<length-margin; j++) strip.push(data[origin+i*inward+j*step])
    return median(strip)
  })
  const low=Math.min(...profile), high=Math.max(...profile)
  return high-low<55 ? 0 : profile.findIndex(x => x>=(high+low)/2)
}

function support(data: Uint8Array, offset: number, dx: number, dy: number,
                 width: number, height: number, n: number) {
  const pitch=width/n, radius=Math.max(3,round(.07*pitch))
  const lines:number[]=[]
  let extra=0, intersections=0
  const prefix=new Uint16Array(height+1)
  for (let i=1;i<2*n;i++) {
    const x=round(pitch*i/2)
    for (let y=0;y<height;y++) {
      const p=offset+x*dx+y*dy
      let low=255, high=0
      for (let j=-radius;j<radius;j++) {
        const v=data[p+j*dx]
        low=Math.min(low,v)
        high=Math.max(high,v)
      }
      prefix[y+1]=prefix[y]+Number(high-low>=11)
    }
    const coverage=prefix[height]/height
    if (i%2) extra=Math.max(extra,coverage)
    else {
      lines.push(coverage)
      for (let j=1;j<n;j++) {
        const y=round(height*j/n)
        intersections+=(prefix[y+2*radius]-prefix[y-2*radius])/(4*radius)
      }
    }
  }
  return { lines, extra, cross:intersections/(n-1)**2 }
}

export function subdivide({left,top,right,bottom}: Rect, n: number): Cell[] {
  const dx=(right-left)/n, dy=(bottom-top)/n
  return Array.from({length:n*n},(_,i)=>{
    const c=i%n, r=Math.floor(i/n)
    return { left:left+c*dx, right:left+(c+1)*dx, top:top+r*dy, bottom:top+(r+1)*dy,
      x:left+(c+.5)*dx, y:top+(r+.5)*dy }
  })
}

function inspect({data,width:s}: Gray, bounds: Rect) {
  const {left:x,top:y,right,bottom}=bounds, a=right-x, b=bottom-y, p=y*s+x
  const sides=[inset(data,p,s,1,b),inset(data,p,1,s,a),
    inset(data,p+a-1,s,-1,b),inset(data,p+(b-1)*s,1,-s,a)]
  const [l,t,r,d]=sides
  const w=a-l-r, h=b-t-d
  if (Math.min(...sides)===0 || Math.max(...sides)-Math.min(...sides)>Math.max(2,a*.005) ||
      Math.min(w,h)<96) return
  const origin=p+l+t*s
  const scores=[4,5,6,7,8].map(size=>{
    const v=support(data,origin,1,s,w,h,size), u=support(data,origin,s,1,h,w,size)
    const lines=v.lines.concat(u.lines)
    const coverage=lines.reduce((a,b)=>a+b)/lines.length, weakest=Math.min(...lines)
    const score=.65*coverage+.2*weakest+.15*(v.cross+u.cross)/2-.35*Math.max(0,v.extra-.55,u.extra-.55)
    return {size,score,coverage,weakest}
  }).sort((a,b)=>b.score-a.score)
  const {size,score,weakest}=scores[0]
  if (score<.86 || weakest<.78 || score-scores[1].score<.08) return
  const cells=subdivide({left:x+l,top:y+t,right:right-r,bottom:bottom-d},size)
  return { bounds,size,cells,scores }
}

export function locate(image: Gray) {
  const {boxes,clipped}=frames(image)
  const grids=boxes.map(box=>inspect(image,box)).filter(g=>g!==undefined)
  if (grids.length>1) throw Error('MULTIPLE_CANDIDATES')
  if (!grids.length) throw Error(boxes.length ? 'GRID_UNCERTAIN' :
    clipped ? 'INCOMPLETE_BOARD' : 'BOARD_NOT_FOUND')
  return grids[0]
}
