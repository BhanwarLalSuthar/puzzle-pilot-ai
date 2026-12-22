import '@fontsource-variable/dm-sans'
import './diagnostic.css'
import { Board } from './board.ts'
import { Client } from './client.ts'
import { maxBytes } from './vision/decode.ts'
import type { Observation } from './vision/recognize.ts'
import type { predict, ModelId } from './inference.ts'

type Prediction = Awaited<ReturnType<typeof predict>>
type ImageResult = { observation: Observation; prediction?: Prediction; preview: ImageData }
const client = new Client()
Object.assign(window,{diagnostic:client.request.bind(client)})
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

function reset() {
  figure.hidden=true
  canvas.width=canvas.height=0
  grid.replaceChildren()
  list.replaceChildren()
  time.textContent=''
  const hasFile=!!file.files?.length
  size.disabled=hasFile
  if (!hasFile) render(sample().regions,sample().queens,[],[])
  summary.textContent=hasFile ? 'Ready to read pixels locally.' : 'Run a prediction to load the selected actor.'
}

let generation=0
function busy(value:boolean) {
  cancel.hidden=!value
  for (const control of [actor,size,file,form.querySelector('button')!]) control.disabled=value
  size.disabled=value || !!file.files?.length
}
function stop() {
  generation++
  client.cancel()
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
