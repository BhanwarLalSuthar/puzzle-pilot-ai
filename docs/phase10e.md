# Phase 10E | Browser-native solving and search

**GO for owner review of Phase 10F.** The offline Chrome diagnostic met the proposed
engineering objectives on local Play. All 565 returned solutions passed independent
ground-truth replay. The 35 policy dead ends produced no plans. Keep classical MRV
as the default. Production used Python and FastAPI during this study. The [native agent](phase10f.md) subsequently replaced that inference path. No permission, automation,
training or model change was made.

## Try it

Build and load the unpacked extension as described in the [README](../README.md).
Open `chrome-extension://joeoecaplfjmgkmfpopjpfoeloelflhp/diagnostic.html`.
Choose a sample or a local upright PNG or JPEG, select a solver and press
**Solve locally**. Existing queens stay visible, numbered additions follow
verified order, and the slider replays a prefix. The blue outline shows the
detected frame. Notes stay outside the puzzle. Expand **Decision trace** for
the selected MRV rows or live choices. Coordinates in the UI start at one.
Prediction mode still supports the original top-three diagnostic.

The native Client in `extension/src/native/client.ts` and the production HTTP
client in `extension/src/api.ts` are separate entry points. No runtime switch or
fallback connects them. The diagnostic exposes its Client as `window.nativeRuntime`.
The following console example uses a selected screenshot.

```js
const bytes = await document.querySelector('#capture').files[0].arrayBuffer()
const job = { requestId: crypto.randomUUID(), solver: 'classical' }
const result = await nativeRuntime.solveImage(bytes, job)
if (result.verified) console.table(result.placements)
```

The client accepts `recognize(bytes)`, `solveImage(bytes, job, preview?)`,
`solve(position, job)`, `decide(position, job)`, `cancel(requestId)` and
`dispose()`. Use a fresh buffer per transfer and a distinct ID for each pending job.
A position holds a connected region matrix and occupied row-major action IDs.
The optional job options are `expanded`, `generated`, `evaluations`,
`milliseconds` and, for sampled RL only, `seed` and `temperature`.
A single decision requires a live mode. Read the action from the first decision
on ACTION_SELECTED. Starting another decision starts a new stream. A caller
using individual sampled steps must supply its own per-step seed schedule.

## Python reference audit and guarantees

* [Production dispatch](../src/puzzle_pilot/vision/solution/__init__.py) checks
  solved and observable dead-end inputs before selecting an actor. We return
  ALREADY_SOLVED after empty replay or OBSERVABLE_DEAD_END without inference.
  The latter is separate from a live POLICY_DEAD_END (Python NEURAL_DEAD_END).
* [Row selection](../src/puzzle_pilot/solvers/backtracking.py) forms the union
  of occupied and legal cells. Any uncovered row, column or region prunes the
  node. Otherwise the unfilled row with fewest legal columns wins, then the
  lowest row index. Classical tries increasing columns. Every completion must
  use a candidate in that row. Coverage can only shrink in unoccupied groups.
  A branch can therefore be rejected safely when any required group is empty.
* [Search](../src/puzzle_pilot/search/engine.py) counts an expansion on entry
  to an unsolved node, including failed coverage, a generation before descent,
  one prune per failed coverage check and a backtrack per unsuccessful child.
  The solved leaf costs no expansion. The browser places on a private Board
  and removes only that placement in a finally block, including on failure,
  success or a limit. Row, column, region and immediate diagonal conflicts
  come from the original Board. Distance-two diagonals remain legal.
* Python copies each child and keeps local exhausted states and hybrid rankings.
  Deterministic MRV branches cannot reach the same occupancy by different paths.
  Their first different placements permanently disagree in the same row.
  The browser omits both tables and their counters. No candidate cutoff,
  fallback or additional heuristic applies. Only fully exhausted complete search
  reports PROVEN_UNSOLVABLE.
* [Actors](../src/puzzle_pilot/search/actors.py) and [ranking](../src/puzzle_pilot/search/policy.py)
  use the schema 1 legal plane, descending raw legal logits and ascending
  action ID on ties. The same ten Float32 channels enter one packaged actor.
  Supervised modes select V2-D and RL modes select RL-P2. Hybrids filter the
  global ranking to the MRV row without renormalizing probabilities. Even
  singleton rows incur one evaluation, matching Python budget accounting.
  The ranked counter counts candidates retained in the row, or all legal live
  actions. Live modes never invoke search. Their search-node counters stay zero.
* The [deployment profile](../configs/search/phase7h2.json) supplies the defaults
  of 10,000 expansions, 50,000 generated children, 10,000 evaluations, no
  backtrack cap and 2,000 ms. The browser also bounds live rollouts by elapsed
  time and evaluations. Planning starts after actor acquisition. Count limits
  apply before charging. Monotonic elapsed checks include replay and check after
  inference. A long operation can overshoot before BUDGET_EXHAUSTED is returned.
  A budget stop never proves unsolvability.
* The [native solver](../extension/src/native/search.ts) exports
  `verifySolution(position, actions)`. It rebuilds the input, decodes and
  places every action legally, checks solved occupancy and preserves all initial
  queens. Each successful result contains the original position, existing and
  final coordinates, ordered placements, verification flag, model name and ONNX
  digest where loaded, counters, timings and ID. For images the observation
  carries notes, geometry and cell centers indexed by action. API coordinates
  are zero-based. Only verified results expose plans. Failures keep a reason
  and available decisions. The trace stops growing at 256 decisions per request.
  No solution data enters recognition or policy inputs.
* A rejected image, malformed input, unavailable model and internal failure have
  distinct statuses. The four-entry page queue dispatches one job at a time.
  Cancellation of the head terminates its worker from the page, even in a CPU
  loop or WASM call. This loses warm sessions and partial statistics. A queued
  cancellation removes just that job. CANCELLED returns no placements.
  Sequence and worker identity reject stale replies. No-argument cancellation
  clears all jobs. Disposal permanently closes that client. Explicit actor
  release is serialized, and a later request can reload a released actor.

### Sampling

Production uses NumPy default_rng.choice over rank order. The browser folds a
nonnegative safe integer into a mixed, nonzero xorshift32 state. Different seeds
can map to the same 32-bit state. Each rollout owns its stream. Each live state
uses one row-major inverse-CDF draw. Max-subtracted softmax is evaluated in
double precision at temperature 0.1 through 5, with zero illegal mass. Terminal
states draw nothing. Defaults are seed 42 and temperature 1. Tests exercise
10,000 draws at temperature 2 with expected probabilities 0.25 and 0.75.

## Chrome and Python parity

The input set used 100 distinct Phase 10C development layouts from v1.0
validation, 20 per size, empty and half-filled. One layout per size also supplied
a single remaining placement, solved state and dead end. Three crafted 4×4
cases covered two completions, an impossible partial position and an unsolvable
empty layout. Enumeration independently counted completions on the 18 special
inputs. Python verified both source manifests, model files, tensor fingerprints
and packaged ONNX digests against the Phase 10C export inventory.

| Mode | Identical trajectories / 218 | Identical statuses / 218 | Recorded decisions | Inputs with backtracking |
|---|---:|---:|---:|---:|
| classical | 218 | 218 | 1,152 | 145 |
| supervised-greedy | 218 | 218 | 904 | 0 |
| rl-greedy | 218 | 218 | 907 | 0 |
| rl-sampled | 26 | 183 | 888 | 0 |
| supervised-hybrid | 218 | 218 | 1,000 | 38 |
| rl-hybrid | 218 | 218 | 992 | 31 |

Classical and hybrid expansions, generated children, backtracks, prunes,
evaluations, MRV rows and candidate order matched. Both greedy masks and
trajectories matched through termination. No numerical change affected a
deterministic choice. The closest adjacent legal scores checked in live
rankings differed by 8.94e-6. The smallest adjacent hybrid row gap was
0.001115. Maximum absolute probability error was 1.29e-6 across neural checks.
The multiple-solution case yielded the same per-mode deterministic choices.
All 888 sampled choices matched Python's separate inverse-CDF check using the
browser uniforms on the actual browser states. Ordinary seed-42 streams
differed as expected. Browser and NumPy solved 164 and 167 inputs respectively,
plus five initially solved each. These are integration checks, with no model
selection or generalization claim.

## Offline screenshot check

Chrome 159.0.8154.108 captured 50 fresh Play layouts, ten per size. Seed
10,500,000 + 1,000 × slot + first unused offset excluded the game denylist,
earlier vision and development inventories, and Phase 10D canonical tokens.
Only exclusion identities were used from historical evaluation inventories.
Each layout supplied empty and legally half-filled views. Themes split 50/50,
six viewports ranged from 360×800 to 1440×900, with DPR 1, 1.25 or 1.5.
Five double-board and five blurred variants reused partial views. They are
correlated rejection checks. No inputs were replaced.

The unpacked build ran in disposable offline Chrome for Testing 143.0.7499.4
on Windows 11, Intel CPU, single-threaded ONNX Runtime Web 1.31.1 WASM.
FastAPI ports were closed, HTTP(S) blocked and extension requests monitored.
No unexpected requests or page errors occurred. Cold classical had no model
fetch or WASM instantiation. Only pixels entered recognition. The orchestrator
sent bytes, mode and ID. Reference scoring ran after recording, comparing
oriented regions up to relabeling, notes and queens, replaying against the
DOM-derived initial board and checking each returned center inside the correct
cell. All 100 positives were exact in each mode. All 60 negative attempts
rejected. No invalid accepted observation, altered input, invalid plan,
budget stop or runtime error was observed.

| Mode | Verified / 100 | Partial / 50 | Policy dead ends | Evaluations | Expanded | Backtracks | Prunes |
|---|---:|---:|---:|---:|---:|---:|---:|
| classical | 100 | 50 | 0 | 0 | 959 | 499 | 378 |
| supervised-greedy | 91 | 49 | 9 | 451 | 0 | 0 | 0 |
| rl-greedy | 90 | 50 | 10 | 450 | 0 | 0 | 0 |
| rl-sampled | 84 | 50 | 16 | 444 | 0 | 0 | 0 |
| supervised-hybrid | 100 | 50 | 0 | 510 | 604 | 144 | 94 |
| rl-hybrid | 100 | 50 | 0 | 526 | 643 | 183 | 117 |

### Timings and resources

Milliseconds below. Cold columns are individual fresh pages using the same
development PNG. Startup includes page and worker instrumentation. Load includes
asset and session creation. Warm values use median/P95 across 100 positives per
mode after two development passes. Forward is per ONNX call. Planning includes
encoding, inference, search and final replay. Worker total also includes decode
and recognition. File reading, harness transfer and rendering are excluded.
The high precision of summaries does not imply sub-tick timer accuracy.

| Mode | Startup | Load | Cold total | Recognition | Forward | Planning | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| classical | 101.7 | 0 | 98.7 | 25.05/48.01 | — | 0.10/0.30 | 33.00/64.94 |
| supervised-greedy | 91.8 | 176.8 | 283.3 | 23.90/46.53 | 1.10/1.50 | 5.00/10.51 | 36.10/65.50 |
| rl-greedy | 102.0 | 156.2 | 274.5 | 23.00/47.49 | 1.10/1.70 | 5.00/10.90 | 35.75/67.48 |
| rl-sampled | 91.9 | 129.8 | 206.2 | 23.50/49.31 | 1.10/1.50 | 4.85/9.93 | 35.65/68.87 |
| supervised-hybrid | 71.8 | 135.1 | 210.5 | 23.95/50.98 | 1.10/1.50 | 5.40/16.21 | 39.45/75.35 |
| rl-hybrid | 83.7 | 111.6 | 182.3 | 25.40/48.01 | 1.10/1.57 | 5.40/16.52 | 39.60/72.11 |

Successful versus failed median/P95 totals were 36.10/64.35 vs 33.70/59.42
for supervised greedy, 37.90/68.28 vs 33.00/51.50 for RL greedy and
36.40/68.44 vs 33.15/63.75 for sampled RL. Complete modes had no failed
positives. All three exceeded 99% observed completion. Median planning stayed
under 50 ms classical and 500 ms hybrid. All median totals were below 750 ms.

The measured worker fetched each actor once, instantiated WASM once and
closed 732/732 bitmaps including warmups and 60 identical per-mode repeat
checks. WASM capacity stayed at 16 MiB. Sampled aggregate renderer working
sets rose from 261.5 MiB before loading to 520.4 after the image batch and
499.9 after releasing sessions. Page JS heap at warm samples was 8.5–37.5 MiB.
A separate 126-call fixed-image check with page garbage collection sampled
397.6 to 312.0 MiB at the endpoints, about 1 MiB page heap and 16 MiB WASM.
All 126 bitmaps closed. Page heap excludes the worker. Shared pages may be
double counted. These samples cannot establish peak memory or rule out leaks.

Chrome interrupted expansion, backtracking and inference, observed worker
closure, completed the queued replacement and found zero pending jobs each
time. The test held synchronous expansion and backtracking callbacks for
40 ms so a small puzzle could be interrupted. Inference used a preloaded
session and immediate notification without a delay. The check verifies
cancellation at that stage, without instruction-level WASM instrumentation.
Malformed bytes, a one-evaluation stop, single-step consistency and a simulated
missing asset were also checked. No fallback was available.

After the measurement run, restoring legacy no-argument cancellation changed
only diagnostic.js. The final build repeated controls and fixed-input checks.
The search worker and all other hashes matched. The final build grew from
17,727,320 to 17,738,279 bytes unpacked (+10,959) and from 6,234,639 to
6,238,625 bytes Deflate level 9 (+3,986). No duplicate file hashes, new
dependencies or additional model/WASM copies were found.

## Reproduction and review

Use the existing environment, development fixtures, old inventories and
packaged models. The following records the original procedure in a workspace
with an empty Phase 10E evidence directory. Keep the current evidence. Use
fresh seeds and exclude these identities for future independent checks.

```powershell
npm.cmd --prefix extension run build
# Run scripts/start_local_app.ps1 -WebPort 5185 -ApiPort 8015 in another terminal.
.\.venv\Scripts\python.exe scripts/capture_browser_search.py
# Stop the local app before running offline checks.
.\.venv\Scripts\python.exe scripts/verify_browser_search.py
.\.venv\Scripts\python.exe scripts/verify_browser_search.py --controls
.\.venv\Scripts\python.exe scripts/score_browser_search.py
```

Ignored `experiments/phase10e/` contains the manifest, captures, raw images.jsonl
and boards.jsonl, solver_parity.json, per_fixture_results.csv, offline_verification.json,
controls.json, performance.json, bundle_sizes.json, feasibility_decision.md and
representative_solutions/. The offline record includes Python and package versions,
browser, CPU, command, hashes and request inventory.

The Python suite passed 756 with 18 opt-in skips. The live browser and vision
files passed all 41 tests with live checks enabled. Lab passed six modes and
five viewports. The unchanged production panel verified five real clicks on
one 5×5 Play board in a disposable profile. A first launcher used inconsistent
origins, and a separate account could not read the Lab export. Matching origins
and running the Lab under the project account resolved these setup issues.
Web tests passed 21/21 and extension tests 32/32. Both builds, TypeScript,
ESLint, Ruff, pip check and Git whitespace checks passed. SHA-256 comparison
found 5,876 historical files unchanged across datasets, experiments, model
exports, checkpoints and packaged models.

Phase 10F still needs explicit owner approval, a production runtime boundary,
document and revision binding, fresh observations, safe cancellation and
recovery around ambiguous clicks, and new matched foreground regressions.
The [Phase 10B.1 limitation](phase10b.md) remains. Play itself needs the local
game service. The offline diagnostic requires neither Python nor FastAPI.
