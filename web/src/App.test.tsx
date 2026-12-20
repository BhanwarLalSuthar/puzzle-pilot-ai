// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import App from './App'
import type { Game } from './game'

const fetchMock = vi.fn()
const byId = screen.getByTestId
const cell = (r: number, c: number) => byId(`cell-${r}-${c}`)
const message = () => byId('board-status').textContent
const game: Game = {
  id: 'abc', size: 4, revision: 0, can_undo: false, can_redo: false, moves: 0, undos: 0,
  status: 'IN_PROGRESS',
  regions: [[0,0,0,0],[1,0,0,0],[1,1,2,2],[1,3,3,3]],
  queens: Array.from({ length: 4 }, () => [false,false,false,false]),
}
const placed: Game = { ...game, revision: 1, moves: 1, can_undo: true,
  queens: [[false,false,true,false], ...game.queens.slice(1)] }

function reply(data: object, status = 200) {
  fetchMock.mockResolvedValueOnce({ ok: status < 400, status, json: async () => data })
}
async function click(target: HTMLElement) {
  await act(async () => { fireEvent.click(target) })
}
async function open() {
  reply(game)
  await act(async () => { render(<App />) })
}
beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock)
  HTMLDialogElement.prototype.showModal = vi.fn()
  HTMLDialogElement.prototype.close = vi.fn()
  localStorage.clear()
  fetchMock.mockReset()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('playable surface', () => {
  it('renders one cell per coordinate and joins matching edges only', async () => {
    await open()
    expect(byId('puzzle-board').children).toHaveLength(16)
    expect(byId('puzzle-board').dataset).toMatchObject({ puzzleId: 'abc', revision: '0' })
    expect(cell(1,0).dataset).toMatchObject({ row:'1',col:'0',region:'1',right:'true',bottom:'false' })
    expect(cell(0,1).dataset.bottom).toBe('false')
    expect(cell(1,2).getAttribute('aria-label')).toContain('Row 2, column 3, region 1')
    cell(0,0).focus()
    fireEvent.keyDown(cell(0,0), { key:'ArrowDown' })
    expect(document.activeElement).toBe(cell(1,0))
  })
  it('places and removes only after acknowledgement', async () => {
    await open()
    reply(placed)
    await click(cell(0,2))
    expect(byId('puzzle-board').dataset.revision).toBe('1')
    expect(cell(0,2).dataset.queen).toBe('true')
    expect(byId('queen-count').textContent).toBe('1 of 4')
    reply({ ...game, revision: 2, moves: 2 })
    await click(cell(0,2))
    expect(cell(0,2).dataset.queen).toBe('false')
    expect(JSON.parse(fetchMock.mock.calls[2][1].body)).toEqual({ revision:1, row:0, col:2 })
  })
  it('uses server history flags and resets marks', async () => {
    await open()
    expect(byId('undo').hasAttribute('disabled')).toBe(true)
    reply(placed)
    await click(cell(0,2))
    reply({ ...game, revision:2, moves:1, can_redo:true })
    await click(byId('undo'))
    expect(cell(0,2).dataset.queen).toBe('false')
    expect(byId('redo').hasAttribute('disabled')).toBe(false)
    reply({ ...placed, revision:3 })
    await click(byId('redo'))
    expect(cell(0,2).dataset.queen).toBe('true')
    await click(screen.getByText('Mark'))
    await click(cell(1,1))
    expect(cell(1,1).dataset.mark).toBe('true')
    expect(fetchMock).toHaveBeenCalledTimes(4)
    reply({ ...game, revision: 4 })
    await click(byId('reset'))
    expect(cell(1,1).dataset.mark).toBe('false')
  })
  it('preserves the board on rejection, then allows recovery from a dead end', async () => {
    await open()
    reply({ detail:'Row occupied' },422)
    await click(cell(0,1))
    expect(message()).toBe('Row occupied')
    expect(cell(0,1).dataset.queen).toBe('false')
    reply({ ...placed, status:'DEAD_END' })
    await click(cell(0,2))
    expect(message()).toMatch(/No moves/)
    expect(byId('undo').hasAttribute('disabled')).toBe(false)
  })
  it('starts on the first action, freezes at completion, and clears on restart', async () => {
    vi.useFakeTimers()
    await open()
    const time = () => byId('timer').textContent
    act(() => vi.advanceTimersByTime(5000))
    expect(time()).toBe('00:00')
    reply(placed)
    await click(cell(0,2))
    act(() => vi.advanceTimersByTime(61000))
    expect(time()).toBe('01:01')
    reply({ ...placed, revision: 2, status:'SOLVED', moves:4 })
    await click(cell(1,0))
    expect(screen.getByText('Puzzle completed')).toBeTruthy()
    act(() => vi.advanceTimersByTime(5000))
    expect(time()).toBe('01:01')
    reply(game)
    await click(screen.getByText('Play another puzzle'))
    expect(time()).toBe('00:00')
  })
  it('changes size with a single request even during a slow response', async () => {
    await open()
    let resolve!: (response: object) => void
    fetchMock.mockReturnValueOnce(new Promise(r => { resolve = r }))
    fireEvent.change(byId('size-selector'), { target: { value: '8' } })
    await click(byId('new-puzzle'))
    await click(cell(0,0))
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({ size:8 })
    const rows = Array.from({ length:8 }, (_, i) => Array(8).fill(i))
    resolve({ ok:true, json: async () => ({...game,id:'new',size:8,regions:rows,queens:rows.map(row=>row.map(()=>false))}) })
    await waitFor(() => expect(byId('puzzle-board').children).toHaveLength(64))
  })
  it('persists theme selection', async () => {
    await open()
    await click(screen.getByLabelText('Switch to dark theme'))
    expect(localStorage.getItem('theme')).toBe('dark')
    cleanup()
    await open()
    expect(document.documentElement.dataset.theme).toBe('dark')
  })
  it('offers a retry following a network error', async () => {
    fetchMock.mockRejectedValueOnce(new Error())
    render(<App />)
    const retry = await screen.findByText('Retry')
    expect(message()).toMatch(/local server/)
    reply(game)
    await click(retry)
    expect(cell(0,0)).toBeTruthy()
  })
  it('resynchronizes a stale board without replaying the action', async () => {
    await open()
    reply({},409)
    reply(placed)
    await click(cell(0,1))
    expect(message()).toMatch(/refreshed/)
    expect(cell(0,2).dataset.queen).toBe('true')
    expect(fetchMock.mock.calls[2][0]).toBe('/api/puzzles/abc')
    expect(fetchMock.mock.calls[2][1].body).toBeUndefined()
  })
  it('reads the board once when an acknowledged response is lost or malformed', async () => {
    await open()
    reply({ id: game.id, revision: 1, queens: [] })
    reply(placed)
    await click(cell(0,2))
    expect(cell(0,2).dataset.queen).toBe('true')
    expect(message()).toMatch(/refreshed/)
    expect(fetchMock.mock.calls.map(([url]) => url))
      .toEqual(['/api/puzzles', '/api/puzzles/abc/actions', '/api/puzzles/abc'])
  })
  it('preserves private notes when a failed mutation leaves the revision unchanged', async () => {
    await open()
    await click(screen.getByText('Mark'))
    await click(cell(1,1))
    await click(screen.getByText('Queen'))
    fetchMock.mockRejectedValueOnce(new Error('Connection dropped'))
    reply(game)
    await click(cell(0,2))
    expect(cell(1,1).dataset.mark).toBe('true')
    expect(cell(0,2).dataset.queen).toBe('false')
  })
})
