# Phase 10B | Chrome agent reliability and recovery

[Install and troubleshoot](extension-installation.md) · [Architecture](extension-architecture.md) · [Local vision API](vision-api.md)

## What changed

In Chrome for Testing 143.0.7499.4, I activated PuzzlePilot on one Play tab and opened another Play tab in that window. Phase 10A still displayed Connected and Local Play. A direct capture call on the second tab failed with Chrome's activeTab permission error. Clicking the pinned icon there allowed capture. This reproduces the symptom. The original owner's exact tab history is unknown.

Loopback host access allowed page inspection. Chrome separately requires temporary [activeTab](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab) or broad access for [visible tab capture](https://developer.chrome.com/docs/extensions/reference/api/tabs#method-captureVisibleTab). The manifest is unchanged. Previously every capture failure suggested activation, and both Start and Restart could repeat the same denied attempt. Now the panel tracks evidence by main document and distinguishes denial from quota and renderer failures. Reactivation permits another explicit attempt. Only a real run verifies capture. Closing the panel discards permission evidence.

The panel separates API reachability from vision compatibility, solver availability, page identity, capture and execution. An idle panel shows the last connection check. Use Settings to refresh it. Reconnect and Resume are separate actions. A missing export leaves Fast Solve available when capabilities advertise it. The agent never substitutes a solver.

The previous worker only opened the panel, so its termination could leave a run executing. A worker port and generation check now guard placements. The old cancellation path could read the next run's identifier while handling a late failure. Each run now retains its own ID and drains cancellation before the next start. A toggle sent before cancellation can finish. The only follow-up during cancellation is a bounded read of the bound document, session, revision and target. Closing the panel can prevent even that check. Inspect Play before acting manually. Stop, Take Over and Pause never undo a queen.

## Final build verification

The bounded check used the first Phase 10A layout of each size, seeds 101400 through 101800 in steps of 100. These are regression fixtures. Each mode started once per size, on CPU at Fast speed with RL Exploration seed 42 plus verified steps. Chrome used a disposable profile, the native 360 × 739 panel, a 1088 × 788 CSS viewport and 1.25 device pixel ratio. The harness checked canonical identity before each start, compared every observed revision with the action prefix and reconstructed the terminal board. Only the extension dispatched placements.

| Size | Completions / attempts | Verified placements | Focus pauses |
|---|---:|---:|---:|
| 4×4 | 6/6 | 24 | 0 |
| 5×5 | 6/6 | 30 | 0 |
| 6×6 | 6/6 | 36 | 0 |
| 7×7 | 2/6 | 17 | 4 |
| 8×8 | 0/6 | 0 | 6 |
| Total | **20/30** | **107** | **10** |

All ten incomplete attempts counted as agent execution failures. Chrome reported the Play window unfocused at the pre-placement guard. Attempt 21 paused after three verified RL-greedy actions. Attempts 22–30 paused before placement. The harness kept starting new sessions without checking window focus. I ran the headless Lab regression during this verification. It shared the local API and desktop environment. The cause of the initial loss of focus was not established. Run the native verification separately to reduce interference. The harness now checks focus before each future attempt. The measured extension did not change and the original 30 records stand. There were zero neural dead ends, recognition rejections, unexpected board changes, duplicate placements, removals or recaptures in these 30 attempts. The interruption limits coverage of the largest layouts. No solver comparison is warranted.

## Targeted checks outside the 30 attempts

- Forced worker termination with CDP during Slow execution paused before dispatch. A new worker generation left revision zero unchanged through the pending delay. Resume reached execution again. While attached, the worker survived 36.5 seconds idle. In a separate Chrome process without an attached debugger the worker target disappeared during 40 seconds idle and a toolbar click created a different worker target with the same panel. See the [Chrome lifecycle](https://developer.chrome.com/docs/extensions/develop/concepts/service-workers/lifecycle).
- Closing and reopening the native panel and reloading the extension returned to idle. Reload testing enabled Developer mode inside the disposable profile because Chrome disabled the unpacked build on reload without it. Switching tabs or windows, navigating to Lab, and refreshing during a held recognition response or execution prevented further actions.
- Held capture and neural responses, an immediate pre-placement stop, repeated starts, human input, puzzle replacement, pause during verification, manual placement and removal all exercised cancellation. A delayed action response during Take Over settled exactly one revision. In a separate focus interruption on 8×8 seed 101800, explicit Resume led Supervised AI to a genuine Play dead end after seven verified moves.
- With a 1.0 Chrome scale override, 5×5 seed 49 completed at 80%, 90%, 100%, 110% and 125% zoom. Tests included light and dark Play, hover and keyboard focus. At 150% the 723 × 583 viewport clipped the board and paused at zero. An enlarged 903 × 671 viewport at the same zoom completed. Scrolling back into view and resuming also completed. A native window resize caused one recapture. A native panel resize from 360 to 510 CSS pixels allowed completion. CDP width overrides at 320, 360, 400 and 480 pixels showed no horizontal overflow. The screenshots record actual panel content.
- A temporary overlay cleared after one recapture. An opaque persistent overlay returned BOARD_NOT_FOUND four times including the initial observation and paused without an action. Invalid structure and queen states pause immediately. Recognition settings and thresholds are unchanged.
- Port 8002 was offline before starting. A disposable API then stopped inside the classical solve stage after recognition. Restart and manual Reconnect left the panel paused. A separate held neural response tested cancellation. Panel-only injections exercised HTTP busy, malformed JSON, unsupported version, request timeout and absent export metadata. Fast Solve completed with both models advertised unavailable.
- An independent HTML fixture rendered on local Play's loopback URL with no React or puzzle service exercised the production content port. It accepted one hit-tested placement, rejected a stale revision and rejected the occupied target. This checks interaction only. Vision still supports the local Play renderer only.

## Latency and memory

| Stage | Samples | Median |
|---|---:|---:|
| Native PNG capture | 137 | 61.60 ms |
| Server recognition | 137 | 20.90 ms |
| PNG conversion, API round trip and response validation | 137 | 43.70 ms |
| Nonzero server neural inference per request | 70 | 1.78 ms |
| Dispatch through content reply including guards | 107 | 2.40 ms |
| Dispatch through Play acknowledgment | 107 | 90.00 ms |
| Acknowledgment to next verified observation | 107 | 456.70 ms |
| Full attempts including pauses | 30 | 2.962 s |
| Completed attempts only | 20 | 3.436 s |

Stages overlap. Verification includes the animation delay, Chrome capture pacing and the next observation. Native captures remain at original resolution. The client converts the data URL to a Blob once and drops the capture reference. There are no object URLs. The extension persists only theme and port.

CDP used JS heap in the panel went from 1.67 MiB to 2.78 MiB with a sampled high of 3.57 MiB. The API process working set rose from 64.74 to 153.05 MiB. Sampling occurred before the first attempt and after each size. The API also served the Lab regression during the run. These are different memory measures and cannot establish long-term leak behavior. The server caches actors by device and model. Median model access was 0.0098 ms over 70 nonzero measurements, including initialization. The client reuses each live verification for the next decision and avoids periodic capability requests.

## Standalone assessment inventory

| Component | Remaining dependency |
|---|---|
| Chrome MV3, TypeScript, React | Side panel, temporary grant, native capture, run lifecycle, guarded DOM actions, preview and local HTTP client. Node and Vite build the bundle. Playwright and CDP are test tools. |
| Python 3.14, FastAPI, Uvicorn | Local Play generation, session and revision authority, legal changes and completion. Vision v1 capabilities, observe, step and solve handle admission, validation and dispatch. Moving inference alone would leave Play dependent on its server. |
| OpenCV and NumPy | Native PNG decoding, pixel geometry, grid and region reconstruction, template and symbol evidence, rejection rules and observable feature arrays. |
| Python engine and search | Board validation, legal masks, ten-channel encoder, MRV search profile and budgets, action ordering, seeded sampling and independent plan replay. |
| PyTorch and local inference-v1 exports | The API imports PyTorch even for classical use. Classical search needs no weights. Supervised and supervised hybrid require V2-D. RL greedy, sampled and hybrid require RL-P2. Each export has a model, config, schema, card and pinned checksum manifest. See [export paths](vision-api.md). |

No browser inference migration, training or export conversion was attempted.

## Quality checks

The default Python run passed 753 tests. The live Chrome run passed all 41 cases in the browser and vision modules, including the 18 live cases skipped by default. The unique total was 771. An existing Starlette test client deprecation warning remains. The Lab check exercised six solvers and five viewports. The prior control regression passed, including deliberately wrong coordinates and a wrong visual transition. All six modes completed the separate marked 5×5 regression. The web suite passed 21 tests and the extension passed 13. Both TypeScript checks, both ESLint checks, both production builds, Ruff lint and format, pip check and Git whitespace checks passed.

## Reproduction and evidence

Start the [local app and build the extension](extension-installation.md). The Windows harness needs Chrome for Testing in the Playwright cache, an English desktop, both frozen exports, and free port 8002 for the disposable backend test. Keep the test browser focused. Each launch uses a new temporary profile. The verification file checkpoints after each attempt and refuses mixed builds. Keep existing evidence separate when repeating.

```powershell
.\.venv\Scripts\python.exe scripts/check_extension_recovery.py permissions lifecycle reload_extension cancellation last_guard
.\.venv\Scripts\python.exe scripts/check_extension_recovery.py backend responses vision overlays resize
.\.venv\Scripts\python.exe scripts/check_extension_recovery.py focus_recovery fixture enlarged idle
.\.venv\Scripts\python.exe scripts/check_extension_idle.py
.\.venv\Scripts\python.exe scripts/verify_extension_build.py
```

Ignored output under `experiments/phase10b/` includes `final_build_verification.json` with full build hashes, actions and revision audits, `reliability.json`, `performance.json`, `failure_scenarios.json`, `screenshots/` and the SHA-256 comparison in `integrity.json`. Open `screenshots/index.html` for the gallery. The historical baseline covered 4,131 files under artifacts, checkpoints, datasets and experiments. All matched, including both original model files and pinned manifests.

For a manual check, use a separate Chrome profile, open Play, click the toolbar icon, then open a second Play tab in the same window. Attempt Start there. After a denial verify Start remains blocked after Stop. Click the pinned icon on that tab and start explicitly. Try Slow, switch windows during the highlighted move and return. Check the board before resuming. For natural suspension close worker DevTools, leave the panel idle for at least 40 seconds and inspect the service worker status on the extension card. Chrome controls actual suspension timing. Native toolbar placement, shortcuts and OS scaling can vary.

## Phase 10B.1 focus diagnosis

The ten Phase 10B pauses all came from the pre-placement Chrome window check. The original harness kept launching episodes in the unfocused window, turning the first interruption into nine further paused attempts. The original traces lack Windows foreground process and Chrome focus events, so the first foreground owner cannot be recovered. The last Lab screenshot predates the first interruption screenshot by about 20 seconds. A comparison of the hidden and original PowerShell helpers observed Explorer and VS Code taking foreground, with neither helper PID sampled as foreground. This comparison cannot establish a causal link to the original event.

Launching a disposable profile and opening its panel did not always activate it on the Windows desktop. In one startup trace, Chrome reported its Play window focused while Windows reported another Chrome process in foreground. During the new verification, Explorer took foreground just before attempt 4 and VS Code subsequently held it. The production pre-placement guard paused with no dispatch. During attempt 7, the panel became hidden and reported STOPPED, then Chrome reported that none of its windows had focus. Windows sampled VS Code in foreground. The panel entered verification for the fifth dispatch before its visibility changed, and Play recorded five placements. Four placements were visually verified. The observed revisions matched all five dispatched actions. Tab activation and worker target events did not indicate tab replacement or worker restart during either interruption.

The harness now checks the intended tab, Chrome window and desktop foreground before Start. It can activate its own disposable Chrome window once at launch. Between attempts it waits for focus without bringing the window forward. The toolbar helper runs without a console window, and the new schedule avoids shell-based memory probes during the foreground run. Timestamped JSONL records desktop foreground handles, process IDs, Chrome window and tab events, panel state and visibility, worker targets and episode boundaries. Desktop samples are spaced about 25 ms apart and can miss brief transitions. Production focus guards and the measured extension build are unchanged.

| Outcome | Attempts |
|---|---:|
| Successful completion | 24 |
| Verified neural policy dead end | 4 |
| Recognition rejection | 0 |
| Focus interruption with safety behavior | 2 |
| Automation defect | 0 |
| Total | 30 |

All five original layouts and six modes were attempted. There were 170 visually verified placements, one additional acknowledged placement in the interrupted 5×5 episode, zero duplicate placements and zero removals. The raw harness comparison flags the interrupted 5×5 episode because Play advanced one revision beyond the final visual verification. Its placement prefix and panel events support the safety interruption classification. The acceptance target of 30 uninterrupted terminal outcomes was missed by two. The run stopped at the requested 30 attempts with both interruptions retained.

The separate focus-loss test switched to another window in the disposable browser before the first placement. The original board remained at revision zero through the pause and after focus returned. Only explicit Resume started a fresh scan. Supervised AI then placed seven unique queens on the 8×8 fixture and Play confirmed a genuine dead end.

Evidence is under `experiments/phase10b1/`. See `final_build_verification.json`, `reliability.json`, `verify_focus.jsonl`, `intentional_focus.jsonl`, `intentional.json` and `diagnose_focus.jsonl`. The verification can continue from a partial artifact with the same build and layout inventory. Start the local app, set aside uninterrupted foreground time, and run the following in separate windows of testing with the disposable Chrome window active.

```powershell
.\.venv\Scripts\python.exe scripts/verify_extension_focus.py verify
.\.venv\Scripts\python.exe scripts/verify_extension_focus.py intentional
.\.venv\Scripts\python.exe scripts/verify_extension_focus.py diagnose
```
