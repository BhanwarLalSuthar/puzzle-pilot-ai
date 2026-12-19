# Phase 8B | Playwright browser automation

The Python Playwright agent plays the local Regional Queens app using the same
controls as a person. It reads the rendered board and runs the frozen
[Phase 7H.2 classical MRV profile](../configs/search/phase7h2.json) on an
independent engine board. Existing queens constrain the solution. Dead ends
and proven-unsolvable partial positions return explicit statuses with zero
placement clicks.

## Windows PowerShell

Run the launcher from the repository root in one terminal.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1
```

In a second terminal, use the existing virtual environment and installed Chrome.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.66.1
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 6 --headed --delay-ms 350 --screenshot --keep-open
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --benchmark
.\.venv\Scripts\python.exe -m pytest -q tests\test_browser_live.py --live-browser
```

With `--keep-open`, press Enter in the terminal after viewing the completed
board. Use `--headless` for runs without a visible window. Set the viewport
with `--width` and `--height`. Set the actionability and observation wait
limit with `--timeout-ms` and use `--trace` to save a demo trace. For the
Chromium alternative, run `.\.venv\Scripts\python.exe -m playwright install chromium`
and pass `--browser chromium` to the agent.

## Observation and synchronization

Each context accepts only the configured HTTP loopback origin. A read-only DOM
snapshot waits for the app to settle, maps cells by their row and column
attributes and captures regions, queens, visible notes, progress and status.
The [DOM contract](browser-contract.md) exposes the opaque session ID and
accepted revision to distinguish separate sessions with identical geometry.
Engine reconstruction validates region connectivity, queen legality and status.

The runner privately replays the entire plan in the engine before clicking.
For each action it checks the current observation, switches to Queen mode
when needed and guards the locator with the session ID, revision and empty
target. After one real click it verifies the exact queen set, visible notes,
status and revision against the predicted placement. The final check waits
for the visible win dialog as React opens it separately from the board render.
For an already solved board, the agent checks the visible status and queen
count against engine reconstruction even if the dialog was dismissed.

A click or acknowledgment timeout gives the browser one bounded opportunity
to present the settled state. The agent counts an exact late update as
confirmed and stops on any unconfirmed or divergent result. It never replays a
toggle or clears player progress after an error. A service or browser failure
returns a structured status and captures diagnostics when a page is available.
The solver callable can later accept an alternative planner over the same
independent board. Full plan replay and DOM verification apply to its actions.

## Recorded benchmark

The schedule used 20 new sessions per size from 4×4 to 8×8 in ascending size
and seed order. Each size used seeds 1000–1019 through the documented entry
URL. The unseeded demo instead uses the size selector or New puzzle.
The benchmark kept one headless Chrome process, isolated each episode in a new
1440×900 context and used zero intentional action delay. Failed attempts
would stay in the dataset with their original seed. The 100 sessions contained
98 canonical layouts, including two repeats at size four. A repeat can occur
when different seeds yield symmetric or relabeled layouts.

Windows 11 ran Python 3.14.0, Playwright 1.66.1 and installed Chrome
159.0.8154.58. Browser process startup took 447.7 ms. Each episode's
completion duration starts after context startup and includes seeded frontend
navigation, generation, planning and verification. Generation measures
through the first idle observation. Extraction measures the DOM snapshot,
transfer and parsing and overlaps the generation or execution windows.
Verification measures the observed update after a click, including the final
dialog when applicable. Explicit screenshot capture time and trace export
are outside total completion time. Active tracing can add overhead.
P95 uses the nearest-rank observation.

| Size | Completed | Median completion (ms) | P95 completion (ms) |
|---|---:|---:|---:|
| 4×4 | 20/20 | 745.4 | 830.4 |
| 5×5 | 20/20 | 884.4 | 983.5 |
| 6×6 | 20/20 | 980.7 | 1140.0 |
| 7×7 | 20/20 | 1088.8 | 1171.9 |
| 8×8 | 20/20 | 1203.0 | 1345.7 |

| Stage | Mean (ms) | Median (ms) | P95 (ms) |
|---|---:|---:|---:|
| Per-episode context | 118.4 | 118.8 | 148.5 |
| Navigation and generation | 274.8 | 273.9 | 330.4 |
| DOM extraction, summed per episode | 73.1 | 70.5 | 120.7 |
| Board reconstruction | 0.31 | 0.26 | 0.61 |
| Classical MRV | 2.39 | 2.06 | 6.62 |
| Placement execution | 690.1 | 677.0 | 1006.4 |
| Per-click verification | 35.0 | 31.5 | 69.2 |
| Total completion | 979.5 | 974.0 | 1306.1 |

All 600 attempted placement clicks were confirmed. The benchmark recorded
zero invalid actions, unexpected removals, state mismatches or timeouts.
The first smoke run exposed the render-to-dialog race and informed the
condition-based completion wait before the benchmark.

`experiments/phase8b/` holds `benchmark.json`, `per_episode.csv`,
`summary.json` and `verification.json`. Screenshots named
`benchmark-NxN-1000-{initial,partial,completed}.png` cover the five sizes
under `screenshots/`. The live tests and headed demonstration run separately
from the benchmark schedule.

## Verification

The opt-in Chrome suite passed eight cases. It covered partial boards,
already-solved boards, notes and Queen mode, undo, redo, reset, size changes,
new sessions, light and dark themes, desktop and mobile emulation, dead ends,
unsolvable partial boards, unexpected notes and puzzle replacement, and page
closure. In the delayed-response case the late placement was confirmed once.
In the aborted-request case the agent stopped after one attempted click and
zero placements. The replacement fixture trace is
`experiments/phase8b/failure_traces/integration-stale.zip`.

The headed 6×6 demo completed six placements in 3158.2 ms with 350 ms
of intentional delay per placement. The ordinary Python suite passed 662
tests with the eight live cases skipped by default. All nine frontend tests
passed alongside ESLint, TypeScript, production build, Ruff, pip consistency
and Git whitespace checks. SHA-256 matched all 1,193 files across frozen
models, checkpoints, datasets, historical experiments, logs and `.vscode`.
