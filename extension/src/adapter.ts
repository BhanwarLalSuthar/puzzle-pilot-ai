import {
  captureError, captureWait, Interrupted, Rejection, sameDocument, supported,
  type Page, type Pair,
} from './core.ts'

export type Snapshot = {
  puzzle: string
  revision: number
  layout: string
  viewport: Pair
  busy: boolean
  solved: boolean
  dialog: boolean
}
export type Target = { row: number; col: number; point: Pair }
export type Request =
  | { kind: 'read' }
  | { kind: 'queen' | 'close'; before: Snapshot }
  | { kind: 'place'; before: Snapshot; target: Target }
export type Command = Request & { id: number }
export type Binding = Page & { puzzle: string }

export interface Adapter {
  binding: Binding
  send: (message: Request) => Promise<Snapshot>
  capture: (before: Snapshot) => Promise<{ png: string; elapsed: number } | null>
}

export async function current() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
  const demo = tab?.url === chrome.runtime.getURL('demo.html')
  if (!tab?.id || (!demo && !supported(tab.url)) || tab.status !== 'complete')
    throw new Rejection('Open the offline demo or local Play and click the PuzzlePilot toolbar icon.')
  return { tabId: tab.id, windowId: tab.windowId, demo }
}

export class Mounting extends Rejection {}

// A read-only main-frame probe binds Start to the document shown in the panel.
// The toolbar action grants activeTab for this origin.
export async function playDocument(): Promise<Page> {
  const { demo, ...tab } = await current()
  if (demo) {
    const [context] = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.TAB],
      tabIds: [tab.tabId],
      windowIds: [tab.windowId],
      frameIds: [0],
      documentUrls: [chrome.runtime.getURL('demo.html')],
    })
    if (!context?.documentId) throw new Mounting('Waiting for the offline demo.')
    return { ...tab, documentId: context.documentId, demo: true }
  }
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId: tab.tabId },
    func: () => document.title === 'Regional Queens · PuzzlePilot' &&
      !!document.querySelector('[data-testid="puzzle-board"][data-puzzle-id]'),
  })
  if (!frame?.result || frame.frameId !== 0 || !frame.documentId)
    throw new Mounting('Waiting for local Play.')
  return { ...tab, documentId: frame.documentId }
}

export async function watchWorker(signal: AbortSignal, interrupt: (reason: string) => void) {
  const reason = 'Extension worker stopped. Review Play and resume.'
  signal.throwIfAborted()
  const port = chrome.runtime.connect({ name: 'run' })
  const generation = await new Promise<string>((resolve, reject) => {
    const stop = () => reject(new Interrupted(reason))
    const timer = setTimeout(stop, 3000)
    signal.addEventListener('abort', () => {
      clearTimeout(timer)
      port.disconnect()
      stop()
    }, { once: true })
    port.onDisconnect.addListener(() => {
      void chrome.runtime.lastError
      if (!signal.aborted) interrupt(reason)
      stop()
    })
    port.onMessage.addListener((id) => {
      clearTimeout(timer)
      if (typeof id === 'string') resolve(id)
      else stop()
    })
  })
  return async () => {
    signal.throwIfAborted()
    const id = await chrome.runtime.sendMessage('generation').catch(() => null)
    signal.throwIfAborted()
    if (id !== generation) throw new Interrupted(reason)
  }
}

export function delay(ms: number, signal?: AbortSignal) {
  signal?.throwIfAborted()
  return new Promise<void>((resolve) => {
    const finish = () => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', finish)
      resolve()
    }
    const timer = setTimeout(finish, ms)
    signal?.addEventListener('abort', finish, { once: true })
  })
}

// One run across all extension windows holds a Web Lock. A cold start waits
// a full interval too, so panel recreation cannot reset the capture budget.
export async function connect(
  run: string,
  signal: AbortSignal,
  interrupt: (reason: string) => void,
  selected: Page,
  previous?: Binding,
): Promise<Adapter> {
  let lastCapture = performance.now()
  const { tabId, windowId } = await current()
  if (selected.tabId !== tabId || selected.windowId !== windowId)
    throw new Interrupted('Active tab changed.')
  if (previous && !sameDocument(previous, selected))
    throw new Rejection('Document changed. Start a new run.')
  const checkWorker = await watchWorker(signal, interrupt)
  const focus = (id: number) => {
    if (id !== windowId) interrupt('Window changed. Return to Play and resume.')
  }
  const onSwitch = (info: { windowId: number; tabId: number }) => {
    if (info.windowId === windowId && info.tabId !== tabId) interrupt('Active tab changed.')
  }
  const onLoad = (id: number, change: { status?: string; url?: string }) => {
    if (id === tabId && (change.status === 'loading' || change.url)) interrupt('Page changed.')
  }
  signal.throwIfAborted()
  chrome.windows.onFocusChanged.addListener(focus)
  chrome.tabs.onActivated.addListener(onSwitch)
  chrome.tabs.onUpdated.addListener(onLoad)
  signal.addEventListener('abort', () => {
    chrome.windows.onFocusChanged.removeListener(focus)
    chrome.tabs.onActivated.removeListener(onSwitch)
    chrome.tabs.onUpdated.removeListener(onLoad)
  })
  const documentId = selected.documentId
  if (!sameDocument(selected, await playDocument())) throw new Rejection('Puzzle document changed')
  const port = selected.demo
    ? chrome.runtime.connect({ name: `pilot-demo:${documentId}:${run}` })
    : await connectPlay(tabId, documentId, run, signal)
  signal.throwIfAborted()
  let sequence = 0
  let pending: ((value: Snapshot) => void) | undefined
  let fail: ((error: Error) => void) | undefined
  port.onDisconnect.addListener(() => {
    void chrome.runtime.lastError
    if (!signal.aborted) interrupt('Play disconnected. Restart analysis.')
  })
  port.onMessage.addListener((reply) => {
    if (reply?.id === sequence && reply?.obstructed)
      return fail?.(new Interrupted(String(reply.error)))
    if (reply?.manual === true) return interrupt('Page interaction detected.')
    const p = reply?.page
    if (
      !pending ||
      reply?.id !== sequence ||
      !p ||
      typeof p.puzzle !== 'string' ||
      !Number.isSafeInteger(p.revision) ||
      typeof p.layout !== 'string' ||
      !Array.isArray(p.viewport) ||
      p.viewport.length !== 2 ||
      !p.viewport.every(Number.isFinite) ||
      ![p.busy, p.dialog, p.solved].every((v) => typeof v === 'boolean')
    )
      return fail?.(new Rejection(String(reply?.error ?? 'Invalid adapter response')))
    pending(p)
  })
  signal.addEventListener('abort', () => {
    fail?.(new Interrupted())
    port.disconnect()
  })
  async function guard() {
    const tab = await current()
    signal.throwIfAborted()
    if (tab.tabId !== tabId || tab.windowId !== windowId) throw new Interrupted('Tab changed')
  }
  async function send(msg: Request): Promise<Snapshot> {
    if (msg.kind === 'place') {
      await checkWorker()
      if (!(await chrome.windows.get(windowId)).focused)
        throw new Interrupted('Focus the Play window and resume.')
    }
    await guard()
    signal.throwIfAborted()
    if (pending) throw Error('Overlapping page command')
    const timer = setTimeout(() => fail?.(Error('Page acknowledgment timed out')), 3000)
    try {
      return await new Promise<Snapshot>((resolve, reject) => {
        pending = resolve
        fail = reject
        port.postMessage({ ...msg, id: ++sequence })
      })
    } finally {
      clearTimeout(timer)
      pending = fail = undefined
    }
  }
  const { puzzle } = await send({ kind: 'read' })
  if (previous && previous.puzzle !== puzzle)
    throw new Rejection('Puzzle replaced. Restart analysis.')
  return {
    binding: { ...selected, puzzle },
    send,
    async capture(before) {
      await delay(captureWait(lastCapture, performance.now()), signal)
      const page = await send({ kind: 'read' })
      if (page.puzzle !== before.puzzle || page.revision !== before.revision || page.busy)
        throw new Interrupted('Puzzle changed before capture.')
      if (page.layout !== before.layout || page.dialog !== before.dialog) return null
      signal.throwIfAborted()
      lastCapture = performance.now()
      const data = await chrome.tabs.captureVisibleTab(windowId, { format: 'png' }).catch((error) => {
        throw captureError(error)
      })
      const elapsed = performance.now() - lastCapture
      await guard()
      return { png: data, elapsed }
    },
  }
}

async function connectPlay(tabId: number, documentId: string, run: string, signal: AbortSignal) {
  const [frame] = await chrome.scripting.executeScript({
    target: { tabId, documentIds: [documentId] },
    files: ['content.js'],
  })
  signal.throwIfAborted()
  if (frame?.documentId !== documentId || frame.frameId !== 0) throw new Rejection('Missing Play document')
  return chrome.tabs.connect(tabId, { documentId, name: 'pilot:' + run })
}

// Cancellation closes the command port immediately. A click already sent can
// still settle. Inspect only its acknowledgment in that exact document.
export async function reconcile(binding: Binding, revision: number, target: Target) {
  const { tabId, windowId, documentId, puzzle } = binding
  for (let attempt = 0; attempt < 12; attempt++) {
    await delay(150)
    const tab = await current()
    if (tab.tabId !== tabId || tab.windowId !== windowId) break
    if (binding.demo) {
      if (!sameDocument(binding, await playDocument())) break
      if (await chrome.runtime.sendMessage({
        demoAck: documentId, puzzle, revision, row: target.row, col: target.col,
      }).catch(() => false)) return true
      continue
    }
    const [ack] = await chrome.scripting.executeScript({
      target: { tabId, documentIds: [documentId] },
      args: [puzzle, revision, target.row, target.col],
      func: (id, rev, r, c) => {
        const board = document.querySelector<HTMLElement>('[data-testid="puzzle-board"]')
        return (
          !document.hidden &&
          board?.dataset.puzzleId === id &&
          board.dataset.revision === String(Number(rev) + 1) &&
          board.getAttribute('aria-busy') === 'false' &&
          board.querySelector<HTMLElement>('[data-testid="cell-' + r + '-' + c + '"]')?.dataset
            .queen === 'true'
        )
      },
    })
    if (ack?.result) return true
  }
  return false
}
