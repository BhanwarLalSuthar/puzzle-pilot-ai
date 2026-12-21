# Phase 10A | Autonomous Chrome agent

[Install and run](extension-installation.md) · [Architecture and permissions](extension-architecture.md) · [Vision API](vision-api.md)

The production extension runs in the user's Chrome window and supports only the local Regional Queens Play app. The toolbar action grants capture permission and opens the side panel. Start Agent reads the active tab and runs until completion, interruption, an uncertain observation or a genuine dead end. No upload or manual placement is needed. Fast Solve is the default.

## Matched local integration check

The unpacked build ran **60 episodes on 10 distinct layouts** with two layouts per size, 4×4 through 8×8. Chrome for Testing 143.0.7499.4 ran on Windows with a 1088 × 788 CSS viewport, pixel ratio 1.25 and a 360 × 739 native panel. All modes ran on CPU at Fast speed. The app excluded its consumed benchmarks. The harness took the first two distinct canonical layouts per size starting at seed `101000 + size × 100`, skipping identities in available dataset inventories, vision manifests, Phase 8C and 9C. It saved the inventory before the first episode. The seeds were 101400, 101402, 101500, 101501, 101600, 101601, 101700, 101701, 101800 and 101801. RL Exploration used seed 42 plus the verified step count per run.

| Mode | Completed / 10 | Model dead ends | Verified moves | Median duration |
|---|---:|---:|---:|---:|
| Fast Solve | 10 | 0 | 60 | 3.987 s |
| Supervised AI | 6 | 4 | 56 | 3.700 s |
| Reinforcement AI | 6 | 4 | 56 | 3.675 s |
| RL Exploration | 5 | 5 | 54 | 3.405 s |
| AI + Search | 10 | 0 | 60 | 3.936 s |
| RL + Search | 10 | 0 | 60 | 4.027 s |

Playwright set up each empty session and operated the real panel through its DevTools target. Only the extension placed queens. A test-only observer recorded the visible queen indices on each revision. The harness compared every prefix with the actions, checked the session and final revision and reconstructed the terminal Play position with the existing engine. **47/60 solved, 13/60 reached a confirmed neural dead end.** Across 346 verified placements there were zero unexpected removals or duplicates. No episode had a recognition rejection, state mismatch or automation failure. The sample is small, restricted to one renderer and includes early stops. These timings cannot establish solver superiority.

| Measured stage | Samples | Median |
|---|---:|---:|
| Native PNG capture call | 406 | 64.65 ms |
| Backend recognition | 406 | 18.95 ms |
| Neural inference per request with inference | 186 | 1.33 ms |
| Planning per search request | 30 | 6.50 ms |
| Dispatch through acknowledgment | 346 | 87.10 ms |
| Acknowledgment through visual verification | 346 | 459.15 ms |

Verification includes waits, fresh capture, upload, recognition and any next decision in the same response. Hybrid inference is included in search. Timings overlap. The CSV sums stage samples per episode. JSON retains individual samples, run IDs, actions, build hashes and observed transitions. Timing begins at Start and excludes puzzle creation.

## Controls and regression checks

Windows UI Automation located the pinned action in a disposable test window and sent client-area clicks to that window. Chrome opened the native panel. The test selected controls in the panel document through CDP. It checked layout with emulated widths of 320, 360, 400 and 480 CSS pixels. A separate native divider adjustment increased the panel width from 360 to 460. A real window resize during a pending placement triggered one recapture. A separate solve succeeded at 90% browser zoom.

The agent paused during an outstanding neural decision. Resume after a manual queen verified the four remaining placements. Stop before dispatch produced no click. Manual input paused execution. Replacing the puzzle blocked resume. Tab switching and refresh paused the run. Reloading the panel returned to idle. A delayed Play response during Take Over left exactly one acknowledged move. Lab was disabled. Fault injection in the disposable panel simulated network failure, corrupted pixel coordinates and a wrong post-click queen set. Execution stopped on each. Those faults were excluded from the benchmark.

After measurement the panel cleared stale preview fields on restart and made waits cancellable. API validation was consolidated and observation now returns directly. The measured build remains in `benchmark-build/`. The final extension was checked separately in all six modes with a visible note on a 5×5 fixture, seed 49. These extra checks are outside the 60 episodes. No training, export edits, external automation or Phase 10B work occurred.

## Evidence and reproduction

Generated files are local under `experiments/phase10a/`. See `benchmark.json`, `per_episode.csv`, `verification.json`, `final-smoke.json`, `failure_traces/` and `screenshots/`. The 7.5-second `demo/agent.webm` pairs 47 successive Play and panel captures using their measured timestamps and holds the final frame. The two surfaces are captured sequentially. The extension itself never writes screenshots.

The harness needs the project Playwright package, a local Chrome for Testing binary under `%LOCALAPPDATA%\ms-playwright\chromium-*\chrome-win64`, both exports, an English Windows desktop and the running default app. The recording also uses local FFmpeg. Repeats can use a separate alphanumeric output name. A matching partial benchmark resumes at the next missing episode. A build hash mismatch blocks mixing results.

```powershell
$env:PUZZLEPILOT_EXTENSION_RUN = "repeat01"
.\.venv\Scripts\python.exe scripts/verify_extension.py
.\.venv\Scripts\python.exe scripts/check_extension_controls.py
.\.venv\Scripts\python.exe scripts/smoke_extension_modes.py
.\.venv\Scripts\python.exe scripts/benchmark_extension.py
.\.venv\Scripts\python.exe scripts/record_extension.py
.\.venv\Scripts\python.exe -m pytest -q --live-browser
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
git diff --check
cd extension
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run build
```

For a manual lifecycle check on other Chrome versions, open Play, click the pinned action, start Slow, close the panel and wait for any dispatched click to settle. Reopen it and confirm no new moves until Start. Repeat after reloading the unpacked extension, after switching tabs and after resizing Chrome. A revoked grant requires a new toolbar click. Worker suspension was not forced.

Validation passed 753 default Python tests, 18 live browser cases, five AI Lab viewports, 21 web tests and five extension tests. TypeScript, lint and production builds passed in both projects. Ruff, pip dependency checks and Git whitespace checks passed. The Python suite reported an existing Starlette test-client deprecation warning. SHA-256 comparison found all 4,063 pre-existing files under artifacts, checkpoints, datasets and experiments unchanged.
