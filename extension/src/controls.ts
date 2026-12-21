import type { Request, Snapshot, Target } from './adapter'

// These operations must be synchronous so the snapshot guard and DOM action
// execute in the same task. Each implementation owns hit testing and occupancy.
export interface PageControls {
  inspect(): Snapshot
  selectQueen(): void
  closeCompletion(): void
  place(target: Target): void
}

export function dispatch(controls: PageControls, command: Request): Snapshot {
  const page = controls.inspect()
  if (command.kind === 'read') return page
  if (page.busy || JSON.stringify(command.before) !== JSON.stringify(page))
    throw Error('Page changed before interaction')
  if (command.kind === 'close' && page.dialog && page.solved)
    controls.closeCompletion()
  else if (command.kind === 'queen' && !page.solved && !page.dialog)
    controls.selectQueen()
  else if (command.kind === 'place' && !page.solved && !page.dialog)
    controls.place(command.target)
  else throw Error('Unexpected control')
  return page
}
