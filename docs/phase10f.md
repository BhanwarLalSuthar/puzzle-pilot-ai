# Phase 10F | Autonomous solving in Chrome

[Install the extension](extension-installation.md) · [Architecture](extension-architecture.md)

Start Agent uses the extension's dedicated module worker for perception,
inference and search. Fast Solve is the default. Only the local Play root
and `#play` at 127.0.0.1 or localhost on ports 5173–5175 are supported.
The React game still needs its game API. The static test fixture below is
the only offline game used for this check. No external sites were tested.

## Execution and failure boundaries

The agent first checks its document-bound control port and the local worker.
A screenshot stays in extension memory. The panel transfers the original
PNG buffer. The worker decodes, recognizes pixels and releases the canvas
and bitmap. Recognition uses unchanged Phase 10D settings. The panel
reconstructs the board, keeps notes separate and checks the expected
position. It never supplies the worker with DOM labels or an answer.

The [runtime](../extension/src/native/runtime.ts) wraps the Phase 10E Client.
Its handshake requires no neural dependency. A dynamic import selects
single-threaded WASM on demand. The selected FP32 actor must match the
compiled digest, metadata, byte count, input and output schema. A missing
model, corrupt export or initialization failure stops the request.
Rebuilding with verified assets or explicitly choosing Fast Solve allows a
new analysis. There is no inference fallback or backend port setting.

Live modes generate exactly one action per accepted nonterminal observation.
Sampling uses the Phase 10E PRNG with seed 42 plus verified placements in
the current run. The historical NumPy sampler follows a different stream.
Classical and hybrid modes require verified complete plans. Independent
panel replay checks every move against the original board. Later clicks use
the fresh geometry and require an exact match to the predicted state.
A solved Play dialog is closed through its documented button. The final
scan and game status must agree.

Only observation can retry. Up to three additional captures are shared across
temporary uncertainty and layout movement. Chrome capture starts are spaced
at least 540 ms apart. If a focus ring or overlay interferes, clear it and
press Resume. Persistent uncertainty leaves the board alone. A control
interruption, lost worker or stale document stops dispatch. Stop and Take
Over abort active jobs. An issued click can settle once. Reconciliation
only reads the intended target. Restart or resume always starts a new scan.
Closing a panel can prevent reconciliation. Inspect Play before continuing.

## Verification protocol

The unpacked production build runs in disposable Windows Chrome for Testing
profiles. The harness activates the pinned action, operates the real side panel
and records browser events. Playwright does not place queens. It reads Play
only for setup and independent scoring. A test-only route fulfills the
[offline fixture](../scripts/native_fixture.html) on the existing supported
origin using Play styles and crown artwork. It implements local legality,
revision updates and terminal status without an answer key. Ports 8000–8002
are checked closed before this run. The second layer uses actual React Play
on port 5174 with its own game server on 8001.

The browser context limits web traffic to the test origin and blocks vision,
prediction and Lab API paths. The panel and dedicated worker additionally
block HTTP and HTTPS via CDP before Start. CDP records their requests,
excluding in-memory data URLs. The worker probe counts actual asset fetches,
WASM instantiations and bitmap closure. The extension CSP also applies during
startup before attachment. No permission grants general host access.
Network observations cover these targets and the monitored page, without
claiming an OS-wide network audit.

The matched inventory uses two layouts per size, 4 through 8. Each slot
takes the first fresh canonical identity starting at 10,600,000 + 1,000 × slot.
Exclude the application's protected identities and the prior dataset, vision,
8C, 9C, 10A and 10C–E inventories. Freeze all ten before starting the first
episode. Each mode gets one Fast attempt per layout. The observer records
every revision's occupied cells, checks the session, compares each prefix,
and checks the terminal state independently. The report also replays terminal
trajectories through PuzzleBoard after collection. These local measurements
are integration evidence. Do not tune policies or recognition on the results.

## Recorded outcomes

Chrome for Testing 143.0.7499.4 on Windows 11, CPU, one WASM thread.
Play measured 1088 × 788 CSS pixels at DPR 1.25, with a 360 × 739 panel.
The original capture was 1360 × 985. All ten layouts ran in all six modes.

| Mode | Completed / 10 | Policy dead ends | Verified moves | Median episode (s) |
|---|---:|---:|---:|---:|
| Classical | 10 | 0 | 60 | 4.79 |
| Supervised greedy | 10 | 0 | 60 | 4.66 |
| RL greedy | 9 | 1 | 59 | 4.70 |
| RL sampled | 10 | 0 | 60 | 4.45 |
| Supervised hybrid | 10 | 0 | 60 | 4.78 |
| RL hybrid | 10 | 0 | 60 | 4.58 |

The 419 scans yielded 419 accepted observations, 359 verified placements,
59 completions and one confirmed RL greedy dead end on a 5×5 board.
All terminal trajectories passed independent replay. No search budget stop,
rejection, model failure, automation failure, worker crash, duplicate,
removal, unverified acknowledgment or state mismatch was observed.
The webpage created sessions and submitted ordinary Play placements.
No unexpected requests or HTTP inference requests were observed.
The extension fetched the local inference module, WASM, two metadata
reads and one copy of each actor.

**Foreground limitation.** Chrome reported focus and no interruption during
the 60 attempts. The desktop PID did not match the disposable browser at
any of the 60 starts or ends. The shared-desktop check therefore cannot
establish 60 uninterrupted Windows foreground runs. During earlier fixture
setup, the strict desktop preflight timed out twice. One separately started
fixture run stopped on visibility loss before its first capture, at zero
placements. These were separate from the matched inventory. The final
offline fixture used Chrome's guards and recorded desktop events. Classical,
sampled RL and both hybrids completed. Both greedy modes ended without a
legal action. All 28 bitmaps closed. No FastAPI service was needed.

### Performance and resources

The first panel-to-worker handshake took 15.1 ms. The first V2-D load took
606.7 ms including ONNX startup. RL-P2 took 115.2 ms in the same worker.
The two sessions stayed resident for the batch. WASM instantiated once
and its final observed linear capacity was 16 MiB. The probe counted
419/419 closed bitmaps. These are resource checks, not peak memory or a
long-term leak test. The unpacked build was 17,739,533 bytes. Deflate at
level 9 measured 6,239,816 bytes in memory. No archive was saved.

| Stage | Samples | Median ms |
|---|---:|---:|
| Chrome PNG capture | 419 | 127.80 |
| Worker decode | 419 | 29.50 |
| Recognition excluding first scan | 418 | 96.35 |
| One live forward excluding first per actor | 177 | 3.80 |
| Search including hybrid inference and worker replay | 30 | 13.65 |
| Dispatch to game acknowledgment | 359 | 112.60 |
| Acknowledgment through visual verification | 359 | 519.10 |
| Start to terminal report | 60 | 4,617.75 |

Verification includes animation delay, capture spacing, capture, recognition
and state checks. Stage sums overlap. [Phase 10A](phase10a.md) reported
64.65 ms capture, 18.95 ms backend recognition, 6.50 ms planning and
459.15 ms verification. Its verification could also include the next
decision. Native verification checks the position before asking for the
next decision. Different layouts, sampling streams, machine load, browser
instrumentation and timing boundaries preclude a speedup or policy claim.

### Investigating earlier timing differences

[10D](phase10d.md) reported 82.15 ms median recognition over 200 positives.
[10E](phase10e.md) reported 23–25 ms across 100 positives per mode.
Both used full images and separated decode, startup and actor load. The
first study warmed with four calls, included DPR 2 and used four views
per puzzle. The second repeated six modes on two views per puzzle with
DPR through 1.5 after two development passes. Neither cropped the inference
input. These are different samples.

The [paired probe](../scripts/profile_native_agent.py) alternated both entry
points on the same two development files in one worker, excluded two initial
passes per file and recorded ten warm observations per cell. Values are median ms.

| Original dimensions | Image decode | Solve decode | Image recognition | Solve recognition |
|---|---:|---:|---:|---:|
| 390 × 844 | 7.95 | 9.15 | 29.00 | 30.75 |
| 2732 × 1536 | 66.00 | 66.90 | 268.05 | 256.20 |

The larger view took about 225 ms just for localization on both paths.
Dimensions and board size vary together. The two paths were much closer on
matched files than the historical aggregates suggest. Machine load was
uncontrolled. The first timing script recorded observations but omitted
solve decode from the summary. Its raw file remains in
`timing_initial.json`. The rerun uses solve's top-level decode field.
These checks cannot assign all of the historical gap to one cause.

### Recovery and visual review

The separate test harness held real capture, decode, region recognition,
model loading, inference entry, classical expansion and hybrid expansion
briefly for cancellation. For the latter three it enabled the existing
worker progress messages. These checks cover stage boundaries, without
instrumenting WASM instructions. Intentional delay and second-frame
verification were also interrupted. No new placement followed cancellation.
Take Over during verification left one issued placement. A missing actor
paused at revision zero. Explicitly resuming with Fast Solve completed five
moves. Corruption, WASM instantiation failure, a worker exception, service
worker suspension, tab switch and trusted manual input all paused safely.
Closing during a pending move left revision zero and reopening started idle.
Blur caused four rejected scans and a pause. A partial resume retained the
first queen and an unrelated user mark.

`experiments/phase10f/` holds the build manifest, per-episode CSV, raw
reports, network records, foreground traces, timings and controls. Phase
holds apply only to the control screenshots. The normal-speed
`demo/native-agent.webm` uses actual Play and panel images on the measured
timeline. The recording starts with Play alone, then shows the newly opened
panel, AI + Search selection and verified completion. It excludes unrelated
desktop content, toolbar chrome and the pointer. The narrow screenshot
uses a 300 CSS pixel emulated panel viewport.

The game traffic comprised 83 session creations including setup and
inventory selection, and 359 placement requests. Session IDs were redacted
in network evidence. The demo decoded to 136 frames at 10 fps. See
`verification.json` for evidence hashes and test commands. Python passed
756 tests with 18 opt-in skips. The live browser and vision files passed
41 tests. Lab passed six modes and five viewports. Web passed 21 tests
and the extension passed 37. Both builds, TypeScript, ESLint, Ruff,
pip check and whitespace checks passed. Source tensor fingerprints matched
the export inventory and all 6,508 historical file hashes were unchanged.

## Reproduction

Use the existing private assets and historical inventories. Build from the
repository root. Use a fresh evidence workspace for a new recorded study.
Keep published local evidence and any interrupted attempts. The scripts
require Windows, the project Python environment, Playwright's Chrome for
Testing, and the existing local encoder for the demo.

```powershell
npm.cmd --prefix extension run build
.\.venv\Scripts\python.exe scripts/verify_native_agent.py inventory
.\.venv\Scripts\python.exe scripts/report_native_agent.py manifest
# With the local game stopped
.\.venv\Scripts\python.exe scripts/verify_native_agent.py offline
# In a second terminal start the game
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1 -WebPort 5174 -ApiPort 8001
# With the game running
.\.venv\Scripts\python.exe scripts/verify_native_agent.py integration
.\.venv\Scripts\python.exe scripts/report_native_agent.py
.\.venv\Scripts\python.exe scripts/check_native_controls.py
.\.venv\Scripts\python.exe scripts/record_native_agent.py
.\.venv\Scripts\python.exe scripts/profile_native_agent.py
```

For an independent owner-run foreground check use
`.\.venv\Scripts\python.exe scripts/verify_native_agent.py benchmark`
with the same build, inventory and game. Bring only the disposable window
to the foreground manually and leave it there. That command requires the
expected Windows browser PID before every attempt. It writes separately
under `experiments/phase10f/owner/`. Neither path calls the historical
Windows focus activation helper. The integration command checks Chrome's
active tab, focused window and panel visibility and records Windows foreground
samples independently. All production focus and cancellation guards apply.

## Release boundaries

Keep generated models, evidence and builds private. A clean checkout can
build the classical extension. Neural distribution still needs an approved
asset delivery process, licensing and attribution review, reproducible
packaging, signing and release testing. No weights or release archive were
published. No training, public site adapter or Phase 10G work was performed.
