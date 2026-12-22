import '@fontsource-variable/dm-sans'
import './diagnostic.css'
import { Board } from './board.ts'
import { Client } from './client.ts'
import { modes, type Mode, type Result } from './search.ts'
import { maxBytes } from './vision/decode.ts'
import type { Observation } from './vision/recognize.ts'
import type { predict, ModelId } from './inference.ts'

type Prediction = Awaited<ReturnType<typeof predict>>
type ImageResult = { observation: Observation; prediction?: Prediction; preview: ImageData }
const client = new Client()
Object.assign(window,{diagnostic:client.request.bind(client),nativeRuntime:client})
const solver=document.querySelector<HTMLSelectElement>('#solver')!
const replay=document.querySelector<HTMLInputElement>('#replay')!
const seed=document.querySelector<HTMLInputElement>('#seed')!
const temperature=document.querySelector<HTMLInputElement>('#temperature')!
const details=document.querySelector('details')!
const heading=document.querySelector('h2')!
for (const mode of modes) solver.add(new Option(mode,mode))
const form = document.querySelector('form')!
const actor = document.querySelector<HTMLSelectElement>('#actor')!
const size = document.querySelector<HTMLSelectElement>('#size')!
const file = document.querySelector<HTMLInputElement>('#capture')!
const cancel = document.querySelector<HTMLInputElement>('#cancel')!
const summary = document.querySelector('#summary')!
const time = document.querySelector('#time')!
const list = document.querySelector('ol')!
const grid = document.querySelector<HTMLElement>('#board')!
const figure = document.querySelector('figure')!
const canvas = document.querySelector('canvas')!
for (let n=4; n<=8; n++) size.add(new Option(n + ' × ' + n, String(n), n===6, n===6))

function sample() {
  const n = Number(size.value)
  const regions = Array.from({length:n}, (_,r) =>
    Array.from({length:n}, (_,c) => (r%2 === 1 && c <= r%3 ? r-1 : r)))
  return { regions, queens: [n-1] }
}

function render(regions:number[][], queens:number[], notes:boolean[], top:number[]) {
  const n=regions.length, ids=regions.flat()
  grid.style.gridTemplateColumns = 'repeat(' + n + ',1fr)'
  grid.replaceChildren(...ids.map((region,i) => {
    const cell = document.createElement('span')
    cell.style.background = ['#afdcca','#ffe1a5','#c8c9fb','#f7bec8','#a7d9ec','#dfefae','#f9cfaf','#e8c6ef'][region]
    if (i%n && ids[i-1]!==region) cell.style.borderLeft='3px solid'
    if (i>=n && ids[i-n]!==region) cell.style.borderTop='3px solid'
    if (queens.includes(i)) cell.textContent = '♛'
    if (notes[i]) cell.dataset.note='×'
    if (top.includes(i)) {
      const rank = document.createElement('b')
      rank.textContent = String(top.indexOf(i)+1)
      cell.append(rank)
    }
    return cell
  }))
}

function preview({preview,observation}: ImageResult) {
  canvas.width=preview.width
  canvas.height=preview.height
  const ctx=canvas.getContext('2d')!
  ctx.putImageData(preview,0,0)
  if (observation.status==='RECOGNIZED') {
    const {left,right,top,bottom}=observation.grid.bounds
    ctx.lineWidth=Math.max(3,preview.width/250)
    ctx.strokeStyle='#207dff'
    ctx.strokeRect(left,top,right-left,bottom-top)
  }
  figure.hidden=false
}

function show(result:Result, notes:boolean[]) {
  const {initial,placements,stats,timing}=result
  heading.textContent=result.verified ? 'Verified solution' : 'No verified plan'
  summary.textContent=[result.solver,result.status,result.reason].filter(Boolean).join(' · ')
  time.textContent=Object.entries(timing).map(([k,v])=>k+' '+v.toFixed(2)+' ms').join(' · ')+
    ' — '+Object.entries(stats).map(([k,v])=>v+' '+k).join(' · ')
  if (!initial) return
  for (const {row,col} of placements) {
    const item=document.createElement('li')
    item.textContent='Row '+(row+1)+', column '+(col+1)
    list.append(item)
  }
  replay.max=String(placements.length)
  replay.value=replay.max
  replay.parentElement!.hidden=!placements.length
  const draw=()=>render(initial.regions,initial.queens,notes,
    placements.slice(0,replay.valueAsNumber).map(p=>p.action))
  replay.oninput=draw
  draw()
  details.hidden=!result.decisions.length
  const coord=(a:number)=>'r'+(1+Math.floor(a/initial.regions.length))+'c'+(1+a%initial.regions.length)
  details.querySelector('pre')!.textContent=result.decisions.map(d=>
    'Depth '+d.path.length+(d.row===null ? ' · chose '+coord(d.action!) : ' · MRV row '+(d.row+1))+
    '\n'+d.candidates.map(a=>coord(a)+(d.probabilities ? ' '+(100*d.probabilities[a]).toFixed(2)+'%' : '')).join(', ')
  ).join('\n\n')+(result.traceTruncated ? '\nTrace capped' : '')
}

function reset() {
  heading.textContent='Top legal actions'
  details.hidden=replay.parentElement!.hidden=true
  replay.oninput=null
  details.querySelector('pre')!.textContent=''
  for (const control of [seed,temperature]) {
    control.parentElement!.hidden=solver.value!=='rl-sampled'
    control.disabled=control.parentElement!.hidden
  }
  figure.hidden=true
  canvas.width=canvas.height=0
  grid.replaceChildren()
  list.replaceChildren()
  time.textContent=''
  const hasFile=!!file.files?.length
  size.disabled=hasFile
  if (!hasFile) render(sample().regions,sample().queens,[],[])
  summary.textContent=hasFile ? 'Ready to read pixels locally.' : 'Solve the sample or run one prediction.'
}

let generation=0
function busy(value:boolean) {
  cancel.hidden=!value
  for (const control of [actor,size,file,solver,form.querySelector('button')!,
    form.querySelector<HTMLInputElement>('#solve')!]) control.disabled=value
  seed.disabled=temperature.disabled=value || solver.value!=='rl-sampled'
  size.disabled=value || !!file.files?.length
}
function stop() {
  generation++
  client.stop()
  busy(false)
  reset()
}
window.addEventListener('pagehide',stop)
form.onchange=reset
form.onreset=()=>{ stop(); queueMicrotask(reset) }
cancel.onclick=stop
form.onsubmit=async event=>{
  event.preventDefault()
  const token=++generation, id=actor.value as ModelId, selected=file.files?.[0]
  reset()
  busy(true)
  summary.textContent='Running ' + id + ' locally…'
  const start=performance.now()
  try {
    if (event.submitter?.id==='solve') {
      const mode=solver.value as Mode
      const options=mode==='rl-sampled' ? {seed:seed.valueAsNumber,temperature:temperature.valueAsNumber} : {}
      const job={solver:mode,requestId:crypto.randomUUID(),options}
      summary.textContent='Running '+mode+' locally…'
      if (!selected) {
        const result=await client.solve(sample(),job)
        if (token===generation) show(result,[])
        return
      }
      if (!selected.size || selected.size>maxBytes) throw Error('Expected 1 byte to 8 MiB')
      const bytes=await selected.arrayBuffer()
      if (token!==generation) return
      const result=await client.solveImage(bytes,job,true)
      if (token!==generation) return
      const {observation,preview:pixels}=result
      if (observation && pixels) preview({observation,preview:pixels})
      show(result,observation?.status==='RECOGNIZED' ? observation.notes.flat() : [])
      return
    }
    let result:Prediction, regions:number[][], notes:boolean[]=[]
    if (selected) {
      if (!selected.size || selected.size>maxBytes) throw Error('Expected 1 byte to 8 MiB')
      const bytes=await selected.arrayBuffer()
      if (token!==generation) return
      const image=await client.request({op:'image',id,bytes,preview:true}) as ImageResult
      if (token!==generation) return
      preview(image)
      const obs=image.observation
      time.textContent=Object.entries(obs.timing).map(([key,v])=>key+' '+v.toFixed(1)+' ms').join(' · ')+' · '
      if (obs.status==='REJECTED' || !image.prediction) {
        summary.textContent='Rejected · '+(obs.status==='REJECTED' ? obs.reason : 'Missing prediction')
        return
      }
      result=image.prediction
      regions=obs.regions
      notes=obs.notes.flat()
    } else {
      const board=sample()
      regions=board.regions
      result=await client.request({op:'predict',id,board}) as Prediction
      if (token!==generation) return
    }
    const queens=result.features.slice(0,regions.length**2).flatMap((v,i)=>v ? [i] : [])
    render(regions,queens,notes,result.top)
    const position=new Board({regions,queens})
    summary.textContent=[id,regions.length+' × '+regions.length,result.status,
      result.mask.filter(Boolean).length+' legal moves'].join(' · ')
    for (const i of result.top) {
      const [r,c]=position.decode(i)
      const item=document.createElement('li')
      item.textContent='Row '+(r+1)+', column '+(c+1)+' · '+(result.probabilities[i]*100).toFixed(2)+'%'
      list.append(item)
    }
    time.textContent+=result.timing.forward.toFixed(2)+' ms inference · '+(performance.now()-start).toFixed(2)+' ms page total'
  } catch (error) {
    if (token===generation) summary.textContent=String(error)
  } finally { if (token===generation) busy(false) }
}
reset()
