# PuzzlePilot browser contract

Phase 8A provides a human interface. The Phase 8B browser agent interacts
only with this local application. Start it from the
[Windows instructions](development-history.md#play-regional-queens-locally).

## Reproducible entry

Open `http://127.0.0.1:5173/?size=4&seed=42` to start a deterministic,
empty board. The default is a fresh 6×6 puzzle. The URL accepts a size
from 4 through 8 and a nonnegative JavaScript safe integer seed. These
parameters apply on page load. Changing size, New puzzle and Play another
puzzle request fresh sessions. Reset keeps the current regions.

## Selectors

Use `data-testid` for the following elements. Read attributes as strings.

| Test ID | Element and contract |
|---|---|
| `puzzle-board` | Group of N² buttons. Wait for existence and `aria-busy="false"`. Read the opaque `data-puzzle-id` and nonnegative decimal `data-revision`. |
| `cell-{row}-{col}` | Native button. Read `data-row`, `data-col`, `data-region`, `data-queen` and `data-mark`. |
| `board-status` | Polite live status. `data-status` comes from the last accepted engine snapshot and is one of `IN_PROGRESS`, `DEAD_END`, `SOLVED`. Text includes contextual feedback. |
| `size-selector` | Native select. Option values are the strings 4 through 8. Changing the value starts a puzzle. |
| `new-puzzle` | Button requesting a fresh layout at the selected size. |
| `undo`, `redo`, `reset` | Native buttons. Check `disabled` each time. |
| `timer` | Elapsed minutes and two-digit seconds, initially `00:00`. |
| `queen-count` | Visible progress such as `3 of 6`. |

Row, column and region IDs are zero-based. The cell at row 2, column 1
has test ID `cell-2-1`. Its action index is `2 * size + 1`. Accessible names
use one-based numbers for human readers. Queen and mark attributes have
values `true` or `false`. The right and bottom boundary flags indicate a
different region across an interior edge. Read region IDs directly, even
when the theme changes.

Puzzle IDs identify sessions, including separate sessions with equivalent
layouts. Revision starts at zero and advances with each accepted queen
toggle, undo, redo or reset. Theme, timer and marks have no effect on the
revision. Read marks separately. A queen hides its cell's note when present.
The board status element uses the `alert` class for visible rejection or
dead-end feedback. The client can commit solved status before the native
completion dialog opens. Wait for the dialog separately after the final click.

## Interaction and synchronization

1. Select **Queen** or **Mark** by button name and check `aria-pressed`.
   Mark toggles a private note on an empty cell. A queen hides an underlying
   note. Clicking a queen removes it in either mode.
2. Click one cell or Tab into the board, use arrows to move, then Enter or
   Space to activate. Home and End move to the row's ends. The grid has
   one Tab stop. Focus stays on the selected cell through ordinary updates.
3. Wait for the expected attribute change or visible rejection and an idle
   board. A fast response may finish before an observer sees the busy flag.
   A rejected action preserves placements and history. A stale revision or
   ambiguous acknowledgment triggers a read and a message. Inspect the
   position before acting again.
4. Undo or remove a queen at a dead end. On completion the native dialog
   is named **Puzzle completed**. Close it with Escape or **Close** to review
   the board, or choose **Play another puzzle**.
5. Reacquire the board and cells after creation. On disconnection wait for
   service recovery. Sessions expire after one hour without accepted access
   and can be evicted earlier at capacity. An expired session needs a new puzzle.

Use only the displayed Play puzzle and controls for browser interaction.
Play markup omits solution metadata, expert moves, target distributions,
canonical identities and model outputs.

## AI Lab boundary

The bare root and `#play` open human Play. The separate `#lab` view displays
solver recordings on read-only boards and has no Play test IDs. Its cell
controls inspect probabilities. They cannot submit placements. The agent
continues to use the root and the selectors above. Returning to Play in the
same tab restores the human game while its session is available.
