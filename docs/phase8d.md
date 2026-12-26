# Phase 8D | Interactive AI Lab

Start the [local app](development-history.md#play-regional-queens-locally) and open
[AI Lab](http://127.0.0.1:5173/#lab). The Lab has a separate puzzle session.
Switching back to Play keeps the human position and notes. A page refresh
starts over. The usual single-process session capacity and eviction rules apply.
See the [Phase 8E notes](phase8e.md) for current session expiry and launch options.

## Reading a recording

Selecting a puzzle or solver requests fresh CPU processing. FastAPI computes
the recording before **Run** becomes available. A one-step policy sees each
successive state only after its previous move. The browser receives a sequence
of observations, choices and measurements. It never receives model weights,
generator answers or expert labels.

The timeline starts at zero completed steps. **Decision 1** displays the
position before the first move. The outlined cell is the selected move.
Numbers mark the three highest-ranked legal cells, or fewer when necessary.
Other legal cells have dots scaled by probability. Hover, tap or focus a
legal cell to read a percentage. Turn off the overlay to keep just the
selection. The inspector includes one-based coordinates and the leading
moves. Internal action IDs use zero-based row-major order.

A move probability is the policy's share of the masked distribution. It
does **not** measure correctness or the chance of finishing the puzzle.
Entropy in nats measures the spread of the full legal distribution.
The selected move can fall outside the top three. Hybrid probabilities
refer to the entire legal board before restricting choices to the MRV row.

Pause, step backward or forward, scrub, restart or replay at 0.5× through 4×.
These actions reuse the recording, including every sampled draw. Changing the
puzzle, solver pair or applied sampling settings creates a new recording.
The timeline shows the nominal duration of the precomputed playback at the selected speed.
The client aborts superseded requests, checks identity and revision and discards
unmounted responses. Disconnecting a client can leave bounded work finishing
on the server.

## Solvers and examples

| Selection | API identifier | Behavior |
|---|---|---|
| Classical MRV | `classical` | Plan using minimum remaining values, forward checks and column order |
| Supervised AI | `supervised-greedy` | Maximum legal V2-D logit at each step |
| Reinforcement AI | `rl-greedy` | Maximum legal RL-P2 logit at each step |
| RL Exploration | `rl-sampled` | One draw from temperature-scaled RL-P2 scores per step |
| Supervised + Search | `supervised-hybrid` | MRV with V2-D ordering within the selected row |
| RL + Search | `rl-hybrid` | MRV with RL-P2 ordering within the selected row |

The Lab starts with Supervised AI. Classical MRV remains the deployment and
browser agent default. A private NumPy generator starts with the sampling seed
for each RL Exploration recording. Higher temperatures flatten the distribution.
Live policies get no fallback, undo or hidden search. A dead end means
the engine has no legal placement on the current unsolved board.

The curated examples regenerate empty development boards using the Phase 8A
factory with its consumed-layout exclusions. Their titles describe specific
demonstrations. Outcomes can differ with solver and settings.

| Demo | Size and puzzle seed | Observed CPU run |
|---|---|---|
| Greedy solve | 6×6, 83001 | V2-D chose action 21 (Row 4, Column 4) at 28.6% and solved in six placements. |
| Dead end & recovery | 6×6, 83000 | V2-D stopped after five. A separate V2-D hybrid run solved from the original empty board with 19 backtracks. |
| Policy split | 6×6, 83007 | V2-D opened at action 24 and solved. RL-P2 opened at 13 and reached a dead end after five. |
| Backtracking | 8×8, 83000 | V2-D stopped after seven. V2-D hybrid solved with 23 expansions, 14 neural evaluations and 15 backtracks. |

**New puzzle** creates a random layout at the current size. The puzzle menu
also offers fresh sizes 4–8. The application never opens a held-out dataset.

## Search and comparison

**Solution playback** shows only the sequence verified by engine replay.
**Search exploration** follows planning events. A proposal shows its parent
position and the actual ranking at that expansion. The next event reflects
the attempted placement. A failed forward check ends a branch. A backtrack
shows the position after removal and outlines the vacated cell. A different
proposal can then appear at the same depth. These are private simulated
positions. They do not apply actions to Play or click a browser.
Expansion and ranking evidence accompanies the proposal, so one frame can
represent several low-level events. The totals include discarded branches.
A budget stop gives no proof of unsolvability and supplies no verified plan.

**Compare** processes two distinct solvers sequentially on independent copies
of one snapshot. A shared playback cursor advances each placement path and
holds the shorter path at its outcome. On narrow screens the tabs switch
between those same paths. Comparison shows the recorded paths, with internal
exploration available in the individual solver view. A single puzzle is a
demonstration and cannot establish general performance.

Inference measures ranking, including the model forward pass, masking and
ordering. Sampling and feature encoding are outside ranking time. Planning
includes any neural ranking inside the engine. Total processing covers the
solver run and recording construction after solver acquisition. It excludes
model loading, queueing, HTTP serialization, rendering and playback. These
durations overlap and should never be summed. For search, neural decisions
count evaluated states across the entire search. A dash indicates a stage
that does not apply. Timings vary with machine load and warm-up.

## API and limits

- `GET /api/lab` lists the six identifiers and pinned CPU model metadata.
- `POST /api/puzzles/{id}/lab` accepts the current session revision, size
  and one or two distinct solver identifiers. It returns the same ID and
  revision with one trace per requested solver in order.

```json
{
  "revision": 0,
  "size": 6,
  "solvers": ["supervised-greedy", "rl-sampled"],
  "seed": 42,
  "temperature": 1
}
```

For a single live decision set `single` to true and request one live policy.
The returned status describes the resulting private board. An already terminal
live board has no decisions. Only sampled runs accept seed (0 through 2⁵³−1,
default 42) and temperature (0.1 through 5, default 1). Search requests may
lower the expansion cap with `nodes` (1–256). The Lab caps generated edges,
evaluations and table entries at 256 each and keeps the cooperative two-second
deadline. These are presentation limits, independent of the frozen deployment
profile. A service-wide semaphore allows three outstanding recordings, with one
active CPU recording at a time. Overload or unavailable exports return 503.
Unknown sessions return 404, stale boards 409 and invalid options 422.

The server accepts no layout, client mask, model path or weight data.
`Policy.load` verifies the pinned inference-v1 manifest, payload checksums,
feature schema, configuration and restored tensor fingerprint before caching
each 301,889-parameter actor. Both use frozen FP32 parameters in evaluation
mode under `torch.inference_mode()`. The API checks legal choices and ranking
coverage against the engine. No training or benchmark replay is involved.

## Verification

Run the [repository checks](development-history.md#verify-the-environment) and
[frontend checks](development-history.md#frontend-checks), then run these commands
with the services available and both exports installed.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_browser_live.py --live-browser
.\.venv\Scripts\python.exe scripts/verify_lab.py --video
```

The focused script uses installed Chrome on loopback. It records under
`experiments/phase8d/` and uses a timestamped subdirectory on repeats.
During development the original services remained active. The Lab check
used `scripts/verify_lab.py --url http://127.0.0.1:5174 --video` with a
second loopback API on 8001 and the matching local browser origin enabled
only for that process. The standard launcher still uses 5173 and 8000.

Chrome 159.0.8154.58 on Windows exercised all six modes, exact replay,
sampling, failure, recovery, search removal, comparison, touch controls
and human Play. The 1440×900 and 1366×768 desktop checks and emulated
768×1024, 390×844 and 360×800 checks had square boards and no horizontal
overflow. Full-page mobile captures include the inspector below the fold.
The 14-second `demo.webm` decoded through the final frame in Chrome.
The 16 final captures are in `experiments/phase8d/screenshots/`.

The Python suite passed 690 tests with 17 live cases skipped by default.
All 17 browser regressions passed separately. Vitest passed 16 tests.
Both restored actor fingerprints and all ten export file hashes remained
unchanged. The 800-episode benchmark was not repeated.
