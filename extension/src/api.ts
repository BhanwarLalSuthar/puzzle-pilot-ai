import { modes, ports, type Mode, type Port, type Vision } from './core'

export class ServiceError extends Error {}

async function request(port: Port, path: string, signal: AbortSignal, body?: Blob) {
  if (!ports.includes(port)) throw new ServiceError('Unknown local port')
  const controller = new AbortController()
  const abort = () => controller.abort()
  signal.throwIfAborted()
  signal.addEventListener('abort', abort)
  const timer = setTimeout(abort, body ? 20000 : 4000)
  try {
    const response = await fetch('http://127.0.0.1:' + port + '/api/v1/vision/' + path, {
      method: body ? 'POST' : 'GET',
      body,
      credentials: 'omit',
      redirect: 'error',
      cache: 'no-store',
      signal: controller.signal,
    })
    const data = await response.json()
    if (!response.ok)
      throw new ServiceError(
        data.error === 'BUSY'
          ? 'Backend busy. Try again.'
          : data.failure_reason || data.detail || 'Vision request failed',
      )
    return data
  } catch (error) {
    if (error instanceof ServiceError) throw error
    throw new ServiceError(
      controller.signal.aborted ? 'Backend timed out.' : 'Check the local backend.',
    )
  } finally {
    signal.removeEventListener('abort', abort)
    clearTimeout(timer)
  }
}

export async function capabilities(port: Port, signal: AbortSignal): Promise<Mode[]> {
  const data = await request(port, 'capabilities', signal)
  if (
    data.api_version !== 'v1' ||
    data.vision_available !== true ||
    !data.image_formats?.includes('image/png') ||
    !['observe', 'step', 'solve'].every((name) => data.operations?.includes(name)) ||
    !data.solvers?.classical
  )
    throw new ServiceError('Requires Phase 10A with OpenCV.')
  return (Object.keys(modes) as Mode[]).filter(
    (mode) =>
      data.solvers[mode] &&
      (mode === 'classical' ||
        data.models?.[mode.startsWith('rl') ? 'RL-P2' : 'V2-D']?.available === true),
  )
}

export async function analyze(
  port: Port,
  signal: AbortSignal,
  png: string,
  operation: 'step' | 'solve' | 'observe',
  mode: Mode,
  index: number,
): Promise<Vision> {
  if (!png.startsWith('data:image/png;base64,')) throw Error('Expected a native PNG')
  const body = await (await fetch(png, { signal })).blob()
  const query =
    operation === 'observe'
      ? ''
      : '?solver=' + mode + (mode === 'rl-sampled' ? '&sampling_seed=' + (42 + index) : '')
  const result = await request(port, operation + query, signal, body)
  if (operation !== 'observe' && result.solver !== mode) throw Error('Solver mismatch')
  return result
}
