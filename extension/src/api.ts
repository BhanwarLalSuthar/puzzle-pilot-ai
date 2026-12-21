import { modes, ports, type Mode, type Port, type Vision, type Service } from './core.ts'

export class ServiceError extends Error {
  readonly service: Service
  constructor(message: string, connected = true) {
    super(message)
    this.service = {
      connection: connected ? 'Connected' : 'Offline',
      vision: connected ? 'unavailable' : 'unknown',
      modes: [], issue: message,
    }
  }
}
const malformed = () => new ServiceError('Malformed vision response. Check the API and reconnect.')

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
    controller.signal.throwIfAborted()
    if (!data || typeof data !== 'object') throw malformed()
    if (!response.ok)
      throw new ServiceError(
        data.error === 'BUSY'
          ? 'Backend busy. Wait a moment and reconnect.'
          : data.solver_status === 'MODEL_UNAVAILABLE'
            ? 'Model unavailable. Restore the export or reconnect and choose Fast Solve.'
            : 'Vision request failed (HTTP ' + response.status + '). Check the API.',
      )
    if (data.api_version !== 'v1')
      throw new ServiceError('Incompatible API. Start the v1 vision service and reconnect.')
    return data
  } catch (error) {
    signal.throwIfAborted()
    if (error instanceof SyntaxError) throw malformed()
    if (error instanceof ServiceError) throw error
    throw new ServiceError(
      controller.signal.aborted ? 'Backend timed out. Reconnect when ready.' : 'Start the local API and check the port in Settings.',
      false,
    )
  } finally {
    signal.removeEventListener('abort', abort)
    clearTimeout(timer)
  }
}

export async function capabilities(port: Port, signal: AbortSignal): Promise<Service> {
  const data = await request(port, 'capabilities', signal)
  if (
    !Array.isArray(data.image_formats) || !Array.isArray(data.operations) ||
    data.vision_available !== true ||
    !data.image_formats?.includes('image/png') ||
    !['observe', 'step', 'solve'].every((name) => data.operations?.includes(name)) ||
    !data.solvers?.classical
  )
    throw new ServiceError('Vision unavailable. Check OpenCV and the v1 operations.')
  const available = (Object.keys(modes) as Mode[]).filter(
    (mode) =>
      data.solvers[mode] &&
      (mode === 'classical' ||
        data.models?.[mode.startsWith('rl') ? 'RL-P2' : 'V2-D']?.available === true),
  )
  return { connection: 'Connected', vision: 'available', modes: available }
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
  if (
    (operation !== 'observe' && result.solver !== mode) ||
    typeof result.recognition_status !== 'string' ||
    typeof result.solver_status !== 'string' || !Array.isArray(result.placements) ||
    !['recognition', 'inference', 'model_load', 'search'].every(
      (key) => Number.isFinite(result.timings_ms?.[key]) && result.timings_ms[key] >= 0,
    ) ||
    (result.recognition_status === 'RECOGNIZED' && (
      !Array.isArray(result.cells) || !Array.isArray(result.regions) ||
      !Array.isArray(result.existing_queens) || !Array.isArray(result.notes) ||
      !result.statistics || (operation === 'observe' && result.overall_status !== 'OBSERVED')
    ))
  ) throw malformed()
  return result
}
