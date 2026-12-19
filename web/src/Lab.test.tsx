// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'
import type { Mode, Placement, Trace } from './playback'

// Small transport fixtures. Real actor parity and search replay run through FastAPI.
const fetchMock = vi.fn()
const game = {
  id: 'session', revision: 0, size: 4, regions: [[0,0,0,0],[1,0,0,0],[1,1,2,2],[1,3,3,3]],
  queens: Array.from({ length: 4 }, () => Array(4).fill(false)),
}
function trace(mode: Mode = 'supervised-greedy', actions = [2,4,11,13]): Trace {
  const frames: Placement[] = actions.map((action, i) => ({
    kind: 'place', action, path: actions.slice(0,i), candidates: [],
    ranking: [{ action, probability: 1 }], entropy: 0, inference_ms: 1,
  }))
  return { mode, frames, actions, exploration: [], status: actions.length === 4 ? 'SOLVED' : 'DEAD_END',
    search: null, evaluations: actions.length, inference_ms: actions.length, total_ms: 10 }
}
const response = (body: object) => ({ ok: true, json: async () => body })
const reply = (...traces: Trace[]) => fetchMock.mockResolvedValueOnce(response({ ...game, traces }))
const button = (name: string) => screen.getByRole('button', { name })
const click = (name: string) => fireEvent.click(button(name))
const select = (name: string, value: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } })
const range = () => screen.getByRole('slider') as HTMLInputElement

async function open(record = trace()) {
  fetchMock.mockResolvedValueOnce(response(game))
  reply(record)
  await act(async () => { render(<App />) })
}
beforeEach(() => {
  history.replaceState(null, '', '/#lab')
  localStorage.clear()
  vi.stubGlobal('fetch', fetchMock)
})
afterEach(() => {
  cleanup()
  history.replaceState(null, '', '/')
  vi.useRealTimers()
  vi.unstubAllGlobals()
  fetchMock.mockReset()
})

it('navigates from Play and restores the original human game and theme', async () => {
  history.replaceState(null, '', '/')
  await open()
  expect(screen.getByTestId('puzzle-board')).toBeTruthy()
  fetchMock.mockReset().mockResolvedValueOnce(response(game))
  reply(trace())
  const navigate = (hash: string) => {
    history.replaceState(null, '', hash)
    window.dispatchEvent(new HashChangeEvent('hashchange'))
  }
  expect(screen.getByRole('link', { name: 'AI Lab' }).getAttribute('href')).toBe('#lab')
  await act(async () => navigate('#lab'))
  expect(screen.queryByTestId('puzzle-board')).toBeNull()
  expect(screen.getByText('Decision 1')).toBeTruthy()
  click('Switch to dark theme')
  expect(document.documentElement.dataset.theme).toBe('dark')
  click('Switch to light theme')
  expect(document.documentElement.dataset.theme).toBe('light')
  await act(async () => navigate('#play'))
  expect(screen.getByTestId('puzzle-board').dataset.puzzleId).toBe('session')
  expect(fetchMock).toHaveBeenCalledTimes(2)
})

it('runs, pauses, scrubs, resumes and replays the same recording', async () => {
  vi.useFakeTimers()
  await open()
  click('Run')
  act(() => vi.advanceTimersByTime(1250))
  click('Pause')
  act(() => vi.advanceTimersByTime(5000))
  expect(range().value).toBe('1')
  click('Next step')
  expect(screen.getByText('Decision 3')).toBeTruthy()
  click('Previous step')
  expect(range().value).toBe('1')
  select('Decision timeline','3')
  select('Playback speed','4')
  click('Resume')
  act(() => vi.advanceTimersByTime(313))
  expect(button('Replay')).toBeTruthy()
  click('Replay')
  expect(range().value).toBe('0')
  click('Restart')
  expect(button('Run')).toBeTruthy()
  expect(fetchMock).toHaveBeenCalledTimes(2)
})

it('distinguishes a sampled lower rank, masking and selected cells across replay', async () => {
  await open()
  const sample = trace('rl-sampled', [0,9,15])
  sample.frames[0].ranking = [{action:2,probability:.8},{action:0,probability:.2}]
  reply(sample)
  await act(async () => { select('Solver','rl-sampled') })
  expect(screen.getByLabelText('Sampling seed')).toBeTruthy()
  expect(button('Row 1, Column 1, selected, 20.0%').dataset.selected).toBe('true')
  expect(button('Row 1, Column 3, 80.0%')).toBeTruthy()
  fireEvent.click(screen.getByRole('switch'))
  expect(document.querySelectorAll('.position button')).toHaveLength(0)
  fireEvent.click(screen.getByRole('switch'))
  click('Next step')
  expect(document.querySelectorAll('.position button')).toHaveLength(1)
  click('Previous step')
  expect(button('Row 1, Column 1, selected, 20.0%')).toBeTruthy()
  select('Decision timeline','3')
  expect(screen.getByText(/No legal moves remain/)).toBeTruthy()
  expect(fetchMock).toHaveBeenCalledTimes(3)
})

it('holds a shorter trace at its terminal board during comparison', async () => {
  await open()
  reply(trace(), trace('rl-greedy', [0,9,15]))
  await act(async () => { click('Compare') })
  select('Decision timeline','3')
  expect(screen.getByText('Dead end')).toBeTruthy()
  click('Next step')
  expect(screen.getByText('Solved')).toBeTruthy()
  expect(screen.getByText('Step 3 of 3 · 3 placements')).toBeTruthy()
  expect(document.querySelectorAll('.position .queen')).toHaveLength(7)
})

it('ignores a late response after puzzle replacement', async () => {
  await open()
  let finish!: (value: object) => void
  fetchMock.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
  click('New puzzle')
  const stale = fetchMock.mock.calls[2][1].signal
  fetchMock.mockResolvedValueOnce(response({ ...game, id: 'new' }))
  fetchMock.mockResolvedValueOnce(response({ id:'new',revision:0,traces:[trace()] }))
  await act(async () => { click('New puzzle') })
  await act(async () => finish(response(game)))
  expect(stale.aborted).toBe(true)
  expect(screen.getByText(/Random puzzle · new/)).toBeTruthy()
  expect(fetchMock).toHaveBeenCalledTimes(5)
})

it('rejects a mismatched trace and supports retry', async () => {
  await open(trace('rl-greedy'))
  expect(screen.getByText(/does not match/)).toBeTruthy()
  reply(trace())
  await act(async () => { click('Retry') })
  expect(button('Run')).toBeTruthy()
})

it('renders a terminal empty mask without candidate or placement controls', async () => {
  await open(trace('supervised-greedy', []))
  expect(button('Replay').hasAttribute('disabled')).toBe(true)
  expect(screen.queryByText('Top candidates')).toBeNull()
  expect(document.querySelectorAll('.position button')).toHaveLength(0)
})
