import type { Command, Snapshot } from './adapter'

// This file is injected in the isolated world of a single checked main frame.
;(() => {
  const scope = globalThis as typeof globalThis & { pilotInstalled?: string }
  if (scope.pilotInstalled === chrome.runtime.id) return
  scope.pilotInstalled = chrome.runtime.id
  const boardSelector = '[data-testid="puzzle-board"]'
  const queen = () =>
    [...document.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')].find(
      (button) => button.textContent?.trim() === 'Queen',
    )
  function inspect(): Snapshot {
    const board = document.querySelector<HTMLElement>(boardSelector)
    const status = document.querySelector<HTMLElement>('[data-testid="board-status"]')
    const dialog = document.querySelector('dialog[open]')
    const solved = status?.dataset.status === 'SOLVED'
    if (
      !/^http:\/\/(127\.0\.0\.1|localhost):517[345]$/.test(location.origin) ||
      document.hidden ||
      !['', '#play'].includes(location.hash) ||
      location.pathname !== '/' ||
      document.title !== 'Regional Queens · PuzzlePilot' ||
      !board?.dataset.puzzleId ||
      board.getAttribute('aria-label') !== 'Regional Queens board' ||
      !/^\d+$/.test(board.dataset.revision ?? '') ||
      !queen() ||
      !status ||
      !document.querySelector('[data-testid="new-puzzle"]') ||
      (dialog && (!solved || dialog.querySelector('h2')?.textContent !== 'Puzzle completed'))
    )
      throw Error('Open the local Play board and close any help dialog.')
    const { x, y, width, height } = board.getBoundingClientRect()
    if (
      !width ||
      !height ||
      x < 0 ||
      y < 0 ||
      x + width > innerWidth ||
      y + height > innerHeight ||
      getComputedStyle(board).visibility !== 'visible' ||
      window.visualViewport?.scale !== 1
    )
      throw Error('Fit the entire board in view. Scroll or zoom out, then resume.')
    return {
      puzzle: board.dataset.puzzleId,
      revision: Number(board.dataset.revision),
      busy: board.getAttribute('aria-busy') !== 'false',
      solved,
      dialog: !!dialog,
      viewport: [innerWidth, innerHeight],
      layout: [
        innerWidth,
        innerHeight,
        devicePixelRatio,
        scrollX,
        scrollY,
        x,
        y,
        width,
        height,
      ].join('/'),
    }
  }

  chrome.runtime.onConnect.addListener((port) => {
    if (
      port.sender?.id !== chrome.runtime.id ||
      port.sender.url !== chrome.runtime.getURL('panel.html') ||
      !/^pilot:[a-f0-9-]{36}$/.test(port.name)
    )
      return port.disconnect()
    const events = new AbortController()
    let interrupted = false
    let sequence = 0
    for (const type of [
      'pointerdown',
      'keydown',
      'click',
      'visibilitychange',
      'pagehide',
      'hashchange',
    ]) {
      window.addEventListener(
        type,
        (event) => {
          if (event.isTrusted && !interrupted) {
            interrupted = true
            port.postMessage({ manual: true })
          }
        },
        { capture: true, signal: events.signal },
      )
    }
    port.onDisconnect.addListener(() => events.abort())
    port.onMessage.addListener((msg: Command) => {
      try {
        if (
          interrupted ||
          events.signal.aborted ||
          msg?.id !== ++sequence ||
          !['read', 'queen', 'close', 'place'].includes(msg.kind)
        )
          throw Error('Control interrupted')
        const page = inspect()
        if (msg.kind !== 'read') {
          if (page.busy || JSON.stringify(msg.before) !== JSON.stringify(page))
            throw Error('Page changed before interaction')
          if (msg.kind === 'close' && page.dialog && page.solved) {
            document
              .querySelector<HTMLButtonElement>('dialog[open] button[aria-label="Close"]')!
              .click()
          } else if (msg.kind === 'queen' && !page.solved) {
            if (queen()!.getAttribute('aria-pressed') === 'false') queen()!.click()
          } else if (msg.kind === 'place' && !page.solved && !page.dialog) {
            const {
              row,
              col,
              point: [x, y],
            } = msg.target
            const cell = document.elementFromPoint(x, y)?.closest('button')
            if (
              ![row, col].every((i) => Number.isInteger(i) && i >= 0 && i < 8) ||
              !cell?.closest(boardSelector) ||
              cell.disabled ||
              cell.dataset.testid !== 'cell-' + row + '-' + col ||
              cell.dataset.row !== String(row) ||
              cell.dataset.col !== String(col) ||
              cell.dataset.queen !== 'false' ||
              cell.getAttribute('aria-disabled') !== 'false' ||
              queen()!.getAttribute('aria-pressed') !== 'true'
            )
              throw Error('Mapped target is blocked, occupied or incorrect')
            cell.click()
          } else throw Error('Unexpected control')
        }
        port.postMessage({ id: msg.id, page })
      } catch (error) {
        port.postMessage({ id: sequence, error: String(error) })
      }
    })
  })
})()
