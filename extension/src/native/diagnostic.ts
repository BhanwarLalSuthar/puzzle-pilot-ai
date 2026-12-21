import '@fontsource-variable/dm-sans'
import './diagnostic.css'
import { Board } from './board.ts'
import type { Request } from './diagnostic.worker.ts'
import type { predict, ModelId } from './inference.ts'

const worker = new Worker(new URL('./diagnostic.worker.ts', import.meta.url), { type: 'module' })
let seq = 0
const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>()
let failed: Error | undefined
worker.onerror = event => {
  failed = Error(event.message || 'Diagnostic worker could not start')
  for (const call of pending.values()) call.reject(failed)
  pending.clear()
}
worker.onmessage = ({ data }) => {
  const call = pending.get(data.seq)
  pending.delete(data.seq)
  if (data.error) call?.reject(Error(data.error))
  else call?.resolve(data.result)
}

function request(message: Request) {
  return new Promise((resolve, reject) => {
    if (failed) return reject(failed)
    pending.set(++seq, { resolve, reject })
    worker.postMessage({ seq, request: message })
  })
}

// Internal page only. No content script, external messages or tab access.
Object.assign(window, { diagnostic: request })
const form = document.querySelector('form')!
const actor = document.querySelector<HTMLSelectElement>('#actor')!
const size = document.querySelector<HTMLSelectElement>('#size')!
const summary = document.querySelector('#summary')!
const time = document.querySelector('#time')!
const list = document.querySelector('ol')!
const grid = document.querySelector<HTMLElement>('#board')!
for (let n=4; n<=8; n++) size.add(new Option(n + ' × ' + n, String(n)))
size.value = '6'

function example() {
  const n = Number(size.value)
  const regions = Array.from({length:n}, (_,r) =>
    Array.from({length:n}, (_,c) => (r%2 === 1 && c <= r%3 ? r-1 : r)))
  return { regions, queens: [n-1] }
}

function render(top: number[] = []) {
  const { regions, queens } = example()
  grid.style.gridTemplateColumns = 'repeat(' + regions.length + ',1fr)'
  grid.replaceChildren(...regions.flat().map((region,i) => {
    const cell = document.createElement('span')
    cell.style.background = ['#afdcca','#ffe1a5','#c8c9fb','#f7bec8','#a7d9ec','#dfefae','#f9cfaf','#e8c6ef'][region]
    if (queens.includes(i)) cell.textContent = '♛'
    if (top.includes(i)) {
      const rank = document.createElement('b')
      rank.textContent = String(top.indexOf(i)+1)
      cell.append(rank)
    }
    return cell
  }))
  time.textContent = ''
  list.replaceChildren()
  summary.textContent = 'Run a prediction to load the selected actor.'
}
form.onchange = () => render()
form.onsubmit = async event => {
  event.preventDefault()
  const id = actor.value as ModelId
  const board = example()
  const controls = form.querySelectorAll('button,select')
  controls.forEach(el => el.setAttribute('disabled',''))
  render()
  summary.textContent = 'Running ' + id + ' locally…'
  try {
    const start = performance.now()
    const result = await request({ op: 'predict', id, board }) as Awaited<ReturnType<typeof predict>>
    const elapsed = performance.now()-start
    render(result.top)
    const position = new Board(board)
    summary.textContent = id + ' · ' + result.mask.filter(Boolean).length + ' legal moves'
    for (const i of result.top) {
      const [r,c] = position.decode(i)
      const item = document.createElement('li')
      item.textContent = 'Row ' + (r+1) + ', column ' + (c+1) + ' · ' + (result.probabilities[i]*100).toFixed(2) + '%'
      list.append(item)
    }
    time.textContent = result.timing.forward.toFixed(2) + ' ms inference · ' + elapsed.toFixed(2) + ' ms total'
  } catch (error) { summary.textContent = String(error) }
  finally { controls.forEach(el => el.removeAttribute('disabled')) }
}
render()
