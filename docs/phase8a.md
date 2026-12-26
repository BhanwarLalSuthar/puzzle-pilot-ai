# Phase 8A | PuzzlePilot Regional Queens

PuzzlePilot is a local, single-player web application. See the
[Windows launcher and separate commands](development-history.md#play-regional-queens-locally),
[architecture](architecture.md#local-play-phase-8a) and
[browser contract](browser-contract.md). The app uses fresh 4×4 to 8×8
layouts. No training, inference, hints, browser agent or external service
runs during play.

## Human play

Place one queen per row, column and region. Only immediately neighboring
diagonals conflict. The Queen tool toggles a queen. Mark toggles a local
note on an empty cell. Notes persist under queens until erased or reset.
Undo and Redo apply to queen changes. A new change after Undo clears Redo.
Reset starts the same layout over with no notes, history or elapsed time.
Changing size or requesting a new puzzle replaces the session.

Move count includes accepted placements and removals. Undo has its own
counter. Redo, notes and rejected actions do not increment either count.
The timer uses monotonic timestamps from the first accepted queen action
or note. It stops at the input that produces an engine-confirmed win.
Reopening a solved position by removing or undoing resumes timing.
Refreshing starts another session. Only the theme persists in local storage.

The client uses React 19, TypeScript, Vite, Lucide, CSS Grid, local DM Sans
and Fraunces fonts, and custom SVG artwork. Interior lines depend on
neighboring region IDs. Borders, accessible names and keyboard focus work
independently of color. The board is a single Tab stop with arrow navigation.
Native dialogs handle help and completion. Reduced motion disables transitions
and animations.

## Service contract

Use JSON with one Uvicorn worker on `127.0.0.1:8000`. Vite proxies
`/api` from `127.0.0.1:5173`. Browser origins are limited to HTTP on
port 5173 at localhost or 127.0.0.1. Keep the service local. There is no
authentication or persistent storage.

| Method | Route | Input and effect |
|---|---|---|
| GET | `/api/health` | Returns `{"status":"ok"}` |
| POST | `/api/puzzles` | `{"size":6,"seed":8}` creates a session with HTTP 201. Seed is optional and unsigned 64-bit. |
| GET | `/api/puzzles/{id}` | Reads the current snapshot |
| POST | `/api/puzzles/{id}/actions` | `{"row":0,"col":1,"revision":0}` toggles one cell |
| POST | `/api/puzzles/{id}/undo` | `{"revision":1}` restores the previous position |
| POST | `/api/puzzles/{id}/redo` | `{"revision":2}` reapplies the undone position |
| POST | `/api/puzzles/{id}/reset` | `{"revision":3}` clears the position and history |

All successful puzzle operations return the opaque `id`, `size`, integer
`regions`, Boolean `queens`, `status`, `revision`, `can_undo`, `can_redo`,
`moves` and `undos`. The matrices are row-major. No solution, seed,
expert sequence or training label enters a snapshot. The API uses
PuzzleBoard for legality and status. A dead end means the unsolved
position has no legal next placement. It can still be edited.

The server stores up to 128 least-recently-used sessions with up to
256 prior positions per session. Session IDs use 24 random bytes.
Every successful mutation advances the revision, including reset.
A single lock protects lookup, comparison, update and snapshot.
Requests with unknown IDs return 404. Stale writes return 409 and the
client rereads the position. Invalid input, illegal moves and unavailable
history return 422. Nonlocal browser origins receive 403. Busy or exhausted
generation returns 503. The client retains the last confirmed board on
connection failure and never automatically replays a toggle.

## Generation and benchmark isolation

The API calls PuzzleGenerator with a per-request seed. For sizes 6–8 it
tries eight candidates with delayed fraction 0.25 to encourage fewer
singleton regions. On exhaustion, or directly for sizes 4–5, it uses the
standard legacy settings with a 248-attempt cap. Both passes start from
the same seed. The generator validates region connectivity, counts up to
two solutions and accepts only unique boards. The generator's existing
expert verification stays internal. Sessions receive the empty board.

The packaged `src/puzzle_pilot/api/excluded.txt` is a sorted list of
1,550 canonical layout fingerprints, one per line. It contains just the
test-split fingerprint fields from the v0.1 and v1.0 puzzle inventories
(50 and 500), plus the 500 keys of each consumed v1.1_rl_benchmark and
v1.2_search layout inventory. The test suite pins the list digest.
Passing these fingerprints to both generation passes excludes rotations,
reflections and relabelings. The application needs no historical dataset
access at runtime.

## Generation timing

From the repository root run the standalone CPU benchmark.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_web_generation.py
```

Each pass generated all 500 boards using seeds 0–99 independently at
each size. The first run set `$env:PYTHONPATH="src"` before the same
command. The script now resolves the source directory itself. Measurements
use perf_counter around generate_board, including exclusion and verification,
excluding imports, HTTP and rendering. P95 is the 95th sorted sample.
The system was Windows, Intel Core i7, 16 GB RAM, Python 3.14.0 and
NumPy 2.5.5. Each pass used one sequential caller.

| Size | Initial median / P95 / max (ms) | Repeat median / P95 / max (ms) |
|---|---:|---:|
| 4×4 | 2.56 / 5.17 / 5.89 | 10.93 / 34.32 / 41.49 |
| 5×5 | 8.39 / 28.30 / 82.47 | 46.72 / 176.20 / 354.80 |
| 6×6 | 20.89 / 32.68 / 38.37 | 91.93 / 187.76 / 230.17 |
| 7×7 | 37.38 / 65.67 / 113.21 | 199.53 / 364.51 / 505.91 |
| 8×8 | 50.27 / 100.21 / 159.93 | 290.21 / 537.56 / 786.10 |

Host conditions were uncontrolled. The cause of the timing difference was
not isolated. The observed maximum is no upper bound. Generation runs on
demand in worker threads with two slots, outside the session lock.
React shows loading feedback, blocks duplicate actions and limits fetches
to eight seconds. There is no continuously running preparation queue.

## Verification

The full Python suite passed 638 tests including 22 API cases. The nine
Vitest component tests passed. Checks include ESLint, TypeScript, production
build, Ruff lint and formatting, pip consistency and Git whitespace.
The before and after SHA-256 inventories matched for all 1,183 files in
artifacts, checkpoints, datasets, prior experiments, logs and .vscode.

Headless Chrome 159 on Windows ran against both local services. Device
metrics and touch events were emulated. No physical mobile device was used.
Screenshots in `experiments/phase8a/screenshots/` are ignored by Git.

| Viewport | Fixture (size, seed) | Board width in CSS pixels | Screenshot |
|---|---|---:|---|
| 1440×900 | 6, 8 | 558 | desktop.png |
| 1366×768 | 6, 8 | 525 | laptop-dark.png |
| 768×1024 | 7, 42 | 590 | tablet.png |
| 390×844 | 6, 8 | 359 | mobile.png |
| 360×800 | 8, 42 | 331 | narrow-dark.png |

The five board rectangles were square and fully visible without horizontal
overflow. Inspection covered boundaries, queen contrast, focus, touch,
arrow navigation, Enter and Space, rejection feedback, notes, undo, redo,
reset, size changes, new puzzles, help and theme persistence. The 4×4
seed-42 fixture reached a dead end, recovered and completed after reset.
The completion timer stayed stopped. Additional captures are
`dead-end.png`, `completed.png` and `completed-mobile.png`. The mobile
completion dialog was inset further after the first inspection.
The browser checks are local verification only. Phase 8B awaits review.
