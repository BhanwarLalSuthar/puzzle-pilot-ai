# Phase 8E | Local reliability and integration verification

PuzzlePilot is ready for local development and demonstrations on the verified
Windows setup. Human Play and Classical MRV can run from a clean clone after
dependency setup. Neural modes need separately supplied frozen exports. The app
still uses a single loopback API process with in-memory sessions.

## Confirmed defects and fixes

| Reproduced behavior | Fix |
| --- | --- |
| FastAPI tried to include rejected non-finite values in its error response. Raw `NaN` and overflowed JSON numbers returned 500. | Invalid bodies return safe JSON 422 responses. Unexpected exceptions are logged locally and return generic JSON 500 responses. |
| An ambiguous Play acknowledgment could leave the visible board behind the committed revision. A revision-preserving read could also clear private notes. | Validate snapshots and acknowledgment revisions. Read the current position once after a stale or ambiguous acknowledgment and preserve notes when the revision stays the same. |
| A pending Lab recording hid its solver picker. A malformed frame could reach the renderer. | Keep solver controls mounted and keyboard-focusable through loading and failure. Abort superseded requests and validate response shape, puzzle ID, revision and solver order before showing playback. |
| At the end of budget-limited exploration, playback replaced the visible branch with the empty solution path. | Preserve the final explored position. Show the limiting resource and say that search stopped before verifying a solution. Disable empty playback controls. |
| Idle sessions stayed allocated until another session displaced them. | Reap sessions after one hour without accepted access during the next session operation. Retain the 128-entry least-recently-used cap and bounded undo/redo history. |
| Missing weights surfaced as a generic solver error. | Identify the unavailable export by name and relative directory. Failed loads remain retryable. Classical and human Play remain available. |
| The launcher used fixed ports and a startup delay before the API was ready. | Preflight both loopback ports, coordinate Vite and Uvicorn through the selected port pair, check API health through the proxy, and record per-instance logs. |

The Lab labels the timeline as precomputed and shows its nominal playback
duration at the chosen speed. Inference measures policy ranking. Planning
includes ranking where applicable. Both are measured before animation.
Chrome checks exercised keyboard focus, the playback skip button, disabled
controls, reduced-motion styles, touch interaction and five viewport sizes.
The checked dark-theme contrasts were 8.98:1 for muted text on the page,
14.18:1 for primary text on cards, and 8.14:1 for the focus outline on the page.

## Bounded local check

Chrome 159.0.8154.58 used a fresh API process at port 8003 through Vite on
5176. The ignored receipt is
`experiments/phase8e/20261220-121616-835064/reliability.json`.
The initial attempt used programmatic focus to check keyboard focus styling.
The completed run used Tab and Enter. The earlier partial receipt remains in
the output directory.

| Check | Observed |
| --- | --- |
| Single-solver Lab matrix | 30 recordings across all six modes and sizes 4 through 8. 27 solved and 3 neural dead ends. Six paths ran on the timer and 24 were taken to their final step with the timeline. |
| Repeated interactions | 25 solver switches, 20 counted puzzle replacements, 10 comparisons and 5 Play/Lab round trips that preserved the human board. |
| Comparison outcomes | 17 solved paths and 3 neural dead ends. The shorter lane held its final board. |
| Browser agent | 10 real episodes, 5 verified solves, 5 neural dead ends and 55 confirmed placements. |
| Browser transport | 195 successful API responses. Three injected failures recovered via Retry, including a simulated unavailable backend. Two superseded requests were aborted and no stale response reached the UI. |
| Concurrent API requests | Five recordings raced with a health request. Three completed and two got the expected overload 503. Health returned 200 in 24.7 ms. |
| Runtime errors | Zero unexpected HTTP errors, state mismatches or unhandled page exceptions. Console captured 12 Vite WebSocket diagnostics from intentional blocking by the browser harness and one browser resource error from the injected 502. |
| Actor cache | One successful API load per actor. Independent CPU restoration matched both pinned tensor fingerprints and all ten export files matched their pre-phase hashes. |
| Memory | API working set moved from 516.31 to 532.98 MiB. Browser JavaScript heap after forced GC moved from 0.59 MiB on a blank page to 8.29 MiB after the Lab run. |

The bounded search fault used the real backend with a one-node limit.
The UI retained the attempted placement and showed **Budget exhausted**.
Genuine policy dead ends were confirmed by replay with the puzzle engine.
The before/after memory readings include model caching and browser warm-up.
They provide a baseline for this workload. A long-duration memory trend was
outside this run.

The API regression fixtures also check idle expiry, session isolation,
non-finite validation, model failure on a temporary copy, serialized concurrent
model loading, and successful human requests during a blocked model load.
The Lab accepts at most three outstanding recordings and processes one CPU
recording at a time. Existing search caps still bound expansion, edges, ranking
evaluations, table entries and the recorded event stream.

## Reproduce locally

Follow the [Windows setup](development-history.md#windows-installation), then install
`web/package-lock.json` through `npm.cmd --prefix web ci`. A clean clone
contains the generation exclusion list and the classical search profile.
Play and Classical MRV require neither datasets nor checkpoints.

Copy both complete frozen export directories from the project owner
for neural verification. Each directory must contain `checksums.json`,
`feature_schema.json`, `model.pt`, `model_card.md`, and `model_config.json`.
The expected manifest and restored tensor hashes are recorded below.

| Export directory | Manifest SHA-256 | Tensor SHA-256 |
| --- | --- | --- |
| `artifacts/puzzlepilot_v2_d` | `768c0ce85fccf76c3f4dd5052e00bd6518771bce7b3ed231dc9daaa0c23673c0` | `62d5909fa12b45c325f56e32cc5c1706a13a247aae56f3622919ae19603f6291` |
| `artifacts/puzzlepilot_rl_p2` | `2fde5fcc7c7f32c48305fcbc01b5c501cad574f768ee03f03ae807981abffd80` | `64753267f4b25f178b58185d473c9f062fa5a0a42b9eafce39f52bde6ba6785a` |

Launch the app with an unused port pair. Install Chrome for the browser checks.
Use the fresh launcher's printed log directory and the PID on its
`Started server process` line.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1 -WebPort 5176 -ApiPort 8003
```

```powershell
$apiLog = 'logs/local-app-<instance>/api.stderr.log'
$serverLine = Select-String -LiteralPath $apiLog -Pattern 'Started server process \[(\d+)\]' | Select-Object -First 1
$apiProcess = [int]$serverLine.Matches[0].Groups[1].Value
.\.venv\Scripts\python.exe scripts/verify_phase8e.py --url http://127.0.0.1:5176 --api http://127.0.0.1:8003 --api-pid $apiProcess --api-log $apiLog
.\.venv\Scripts\python.exe -m pytest -q tests/test_browser_live.py --live-browser --browser-url http://127.0.0.1:5176
.\.venv\Scripts\python.exe scripts/verify_lab.py --url http://127.0.0.1:5176 --output experiments/phase8e/lab-browser
```

The bounded check uses seeded curated cases, twenty random local replacements
and fixed browser-agent seeds. Neural outcomes can vary on the randomly
generated layouts. It assesses software behavior over a small workload.
The prior 800-attempt study was left closed.

The verification used the existing pinned Python environment and npm lockfile.
The frontend test and build commands used Vite's runner config loader because
the restricted Windows shell denied the default config bundler's parent
directory lookup.

Launcher checks covered an occupied port, a missing virtual environment,
simultaneous instances on distinct port pairs, readiness through the proxy,
companion cleanup after a frontend exit, and release of both ports when the
PowerShell pipeline was cancelled.

The Python suite passed 697 tests with 17 opt-in browser cases skipped by
default. All 17 passed against the alternate-port app, including the mobile
case using the same configured origin. The focused Lab script passed in all
five viewports. All 21 frontend tests, ESLint, TypeScript, the production build,
Ruff lint and format, dependency consistency and Git whitespace checks passed.

## Deployment readiness

A complete public deployment still needs an approved distribution path for
the neural exports, a production frontend serving setup, and a plan for session
persistence and capacity beyond one local process. If a client leaves during
an accepted request, the server can finish that bounded recording. Session
expiry is checked on access and creation. The launcher owns local development
processes and stores logs on disk. Accessibility verification used a desktop
browser with mobile emulation and selected keyboard and contrast checks.
