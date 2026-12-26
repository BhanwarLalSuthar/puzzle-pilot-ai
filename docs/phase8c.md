# Phase 8C | Trained policies in the local browser

The agent plays the existing local Regional Queens app. Chrome renders every
observation and receives every placement through a Playwright click. No change
to the [DOM contract](browser-contract.md), frontend or game API was needed.

**Keep classical MRV as the default.** It verified every puzzle, used no model
and had the shortest planning time. Use supervised hybrid to demonstrate
neural-guided planning and supervised greedy to demonstrate unassisted decisions.
The two greedy actors tied on this development set.

## Run a demo

Start the [two loopback services](development-history.md#play-regional-queens-locally).
In a second PowerShell terminal at the repository root, choose one command.

```powershell
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 6 --solver classical --headed
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 7 --seed 83000 --solver supervised-greedy --headed --delay-ms 350 --screenshot --trace --video --verbose
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 8 --solver rl-greedy --headed --delay-ms 350
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 8 --solver rl-sampled --sampling-seed 42 --temperature 1 --headed
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 8 --solver supervised-hybrid --headed --delay-ms 350
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 8 --solver rl-hybrid --headed --delay-ms 350
```

Use `--seed` to fix the puzzle independently of `--sampling-seed`. Sampling
defaults to seed 42 and temperature 1. Lower positive temperatures concentrate
probability on the highest scores. `--device cpu` and `--headless` are defaults.
Use `--device cuda` with a CUDA-enabled PyTorch installation and an available GPU.
Use `--keep-open` to inspect the final state until Enter. An unsolved episode
returns a nonzero exit code. The console prints the output directory. Demos
save `demo.json` under `experiments/phase8c/demos/<mode>/` and use timestamped
subdirectories on repeats. Video uses an installed FFmpeg to encode timestamped Playwright trace frames
at 25 fps and hold the last frame for one second. If no encoder is found
directly, the CLI requests Playwright's native video recorder.
Use `--trace` for full rankings and a Playwright trace, and `--verbose` for
the selected action and up to three legal alternatives.

## What makes a decision

| Mode | Decision rule | Browser execution |
|---|---|---|
| Classical (default) | Minimum remaining values (MRV), columns in order | Verified plan |
| Supervised greedy | V2-D from supervised fine-tuning, maximum legal logit | One decision per click |
| RL greedy | RL-P2 from PPO, maximum legal logit | One decision per click |
| RL sampled | RL-P2, draw from temperature-scaled legal logits | One decision per click |
| Supervised hybrid | MRV with V2-D candidate ordering | Verified plan |
| RL hybrid | MRV with RL-P2 candidate ordering | Verified plan |

`Policy.load` pins each inference-v1 manifest and checks every file, the feature
schema, configuration and restored tensor fingerprint. Each export has
301,889 frozen FP32 parameters. The browser process loads the selected actors
once, without a critic or optimizer. Ranking uses evaluation mode and
`torch.inference_mode()`. The actors receive only the ten observable channels.
The legal channel masks cell scores. Cell IDs use zero-based
`row * size + column`. Exact score ties favor the smaller ID.

In live play a verified acknowledgment is the next rendered observation.
The agent reconstructs a new engine board for each decision. It never consults
a solver, the fixture inventory's geometry for inference, labels or a future
position. A legal placement can eliminate every route to completion. Play
continues until the engine and browser agree on a solved board or a dead end,
or a synchronization failure intervenes. There is no undo, retry or rescue.

Planning uses the [Phase 7H.2 limits](../configs/search/phase7h2.json) with a
two-second cooperative deadline, 10,000 expanded states, 50,000 generated
edges, 10,000 evaluations and 10,000 exhausted table entries. Hybrid uses
the cache and orders candidates within the chosen row. The selected action
can rank below the global top three. A candidate may also have failed in an
earlier branch. All planned placements extend the player's original queens
and pass private engine replay. A budget stop identifies the limiting resource.
No fallback runs.

The [Phase 8B executor](phase8b.md) checks the rendered session, revision,
layout, queens, notes and status again after inference or planning. It guards
the target, clicks once and verifies the predicted transition, including the
visible completion dialog. A timeout allows one read to reconcile the update.
A rejected placement, changed state or missing confirmation counts separately
from a legal neural dead end.

## Matched development protocol

```powershell
.\.venv\Scripts\python.exe -u scripts\benchmark_browser.py
.\.venv\Scripts\python.exe scripts\finish_browser_benchmark.py
```

The first command needs both local exports, both services, installed Chrome
and the original `experiments/phase8b/benchmark.json`. It uses the app's seeded
empty-board factory only to prepare fixtures. For each size it takes the
first 20 distinct canonical layouts from seed 83000 upward, excluding the
1,550 consumed test identities and 98 distinct Phase 8B layouts. The generator
verifies uniqueness internally. Only geometry reaches the inventory.

The runner writes `puzzle_inventory.json` and `protocol.json` before play.
Each episode opens the documented seeded URL in a fresh context, matches
both fingerprint and oriented geometry, and uses the rendered board for play.
One headless Chrome process serves 800 episodes at 1440×900, zero added
delay and a 10-second browser timeout. The eight assignments rotate one
position per puzzle. The three sampled trials reset independent NumPy PCG64
streams to seeds 42, 43 and 44 per puzzle. Sampling uses legal scores in
descending order and a stable softmax at temperature 1. Global seed 83001
covers Python, NumPy and PyTorch. CPU inference uses two PyTorch threads.

Repeat the first command unchanged to resume. An exclusive writer lock and
atomic files under `progress/` preserve completed attempts, including failures.
The runner compares the frozen design, source hashes, versions, layout and
assignment identity before reuse. The second command verifies saved records
and regenerates results without rerunning the actors or Chrome.

The endpoint is verified completions per attempted episode. The existing
`PuzzleBootstrap` draws 10,000 paired resamples of canonical puzzles within
size, seed 83002. The sampled arm contributes one mean per puzzle. Percentile
95% intervals describe puzzle variation conditional on these actors and fixed
streams. They do not estimate retraining variability or generalization to a
new distribution. Historical test sets remained closed.

## Reading the local artifacts

All run files are Git-ignored under `experiments/phase8c/`.

- `benchmark.json` holds observations, decisions, counters and model identities.
  `per_episode.csv` and `per_decision.jsonl` provide flat exports.
- `summary.json` separates all attempts from successful episodes by mode and
  size. `comparison.json` contains the four paired differences and their
  per-puzzle contributions. `uncertainty.json` includes per-puzzle means.
- `traces/` contains representative recorded episodes. Join decisions to
  board snapshots by episode and placement depth. The final snapshot for
  each revision includes the settled dialog state. Rankings include legal
  IDs, logits and move probabilities. A selected move's probability measures
  policy mass on that move. It does **not** estimate puzzle completion.
  Hybrid search rankings also cover explored branches outside the final plan.
- `screenshots/` contains terminal captures. `verification.json` records audit
  counts, protected file checks, actor identities and artifact hashes.

Times use milliseconds. End-to-end timing starts after context creation and
includes navigation, generation, observation, decision making, clicks and
confirmation. Explicit screenshot time is excluded. Execution covers the
guarded click loop, including state verification. Ranking includes the
forward pass, transfers, masking and sorting. Hybrid episode totals include
all evaluated nodes. Per-placement timings cover the executed prefix only.
Search time includes ranking. DOM extraction overlaps navigation and execution.
These overlapping stages should not be added together. P95 uses nearest
rank. Memory is the Python process's cumulative peak resident working set,
excluding Chrome and the running app services.


## Observed results

Windows 11, Python 3.14.0, PyTorch 2.11.0+cu128, Playwright 1.66.1 and
installed Chrome 159.0.8154.58 ran the CPU benchmark. Each size contributes
20 attempts per mode, or 60 for sampled RL. Intervals use canonical puzzles.

| Mode | 4?4 | 5?5 | 6?6 | 7?7 | 8?8 | Verified | Rate (95% interval) | Dead ends |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical | 20 | 20 | 20 | 20 | 20 | 100/100 | 100% (100?100) | 0 |
| Supervised greedy | 20 | 16 | 17 | 17 | 13 | 83/100 | 83% (76?90) | 17 |
| RL greedy | 20 | 18 | 15 | 17 | 13 | 83/100 | 83% (76?90) | 17 |
| RL sampled | 60 | 48 | 42 | 32 | 23 | 205/300 | 68.33% (62?74.67) | 95 |
| Supervised hybrid | 20 | 20 | 20 | 20 | 20 | 100/100 | 100% (100?100) | 0 |
| RL hybrid | 20 | 20 | 20 | 20 | 20 | 100/100 | 100% (100?100) | 0 |

Both greedy actors solved 76 puzzles. Each solved seven the other missed.
Both failed on ten. Supervised minus RL greedy was 0 percentage points
(95% paired interval ?7 to +7). Supervised hybrid minus RL hybrid, classical
minus supervised hybrid and classical minus RL hybrid each had 100 paired
ties and a difference of 0 points (0 to 0). With identical outcomes on every
observed puzzle, resampling cannot generate discordant pairs. This supplies
no guarantee of equal performance elsewhere.

All 800 sessions matched their scheduled layouts. The independent replay
confirmed 4,667 of 4,667 placement clicks, 671 completions and 129 genuine
dead ends. No search exceeded its budget. There were zero automation failures,
invalid actions, state mismatches, timeouts or unexpected removals.

### Latency and work

Stage columns give means per attempt in ms. Ranking includes masking and sorting.
The final two columns give median / P95 end-to-end ms.

| Mode | Encoding | Ranking | Planning | Browser execution | All attempts | Successful |
|---|---:|---:|---:|---:|---:|---:|
| Classical | ? | ? | 1.95 | 514.34 | 715.6 / 988.7 | 715.6 / 988.7 |
| Supervised greedy | 0.92 | 9.83 | ? | 488.34 | 734.8 / 970.4 | 716.8 / 974.9 |
| RL greedy | 0.90 | 10.00 | ? | 483.69 | 705.0 / 985.1 | 702.5 / 986.9 |
| RL sampled | 0.87 | 9.67 | ? | 466.55 | 700.8 / 935.5 | 669.0 / 955.4 |
| Supervised hybrid | 0.65 | 6.12 | 8.46 | 488.23 | 683.6 / 981.8 | 683.6 / 981.8 |
| RL hybrid | 0.65 | 6.19 | 8.53 | 489.28 | 699.9 / 946.7 | 699.9 / 946.7 |

Live modes used exactly one forward call per confirmed placement. Counts
were 583 for each greedy actor and 1,701 for sampled RL. Mean live ranking
latency ranged from 1.69 to 1.72 ms per action. Each planner executed 600
clicks. V2-D hybrid evaluated 690 states and averaged 2.29 backtracks per
puzzle. RL-P2 hybrid evaluated 686 and averaged 2.11. Classical averaged
10.64 backtracks. Browser interaction dominated wall time. Shorter failed
trajectories and the size mix of successes affect latency comparisons.

The matrix took 699.90 s. The runner recorded 706.40 s from initialization
through the matrix and actor check, before final JSON serialization. Peak
Python process memory was 551.56 MiB. The matched run used no CUDA inference.
An independent headless CUDA check used RL greedy at size 4, seed 42. It
solved in four placements with 1.32 MiB peak PyTorch allocation, excluding
the driver and context.

### Replay examples and verification

The headed examples are separate from the comparison. The 7?7 example
replays an observed successful fixture. The 6?6 example shows an unassisted
dead end. Paths below are relative to `experiments/phase8c/`.

- `demos/supervised-greedy/20261219-212159-282653/videos/demo-7x7.webm`
  shows seven V2-D decisions and verified completion in a 5.28 s recording.
- `traces/headed-v2d.webm` shows five V2-D decisions on size 6, seed 8
  in 4.32 s. The native recorder expected FFmpeg revision 1013 and produced
  no video with local revision 1011. The saved Playwright trace supplied
  55 timestamped frames to the local encoder. Both WebMs were decoded.
- `screenshots/080-supervised-greedy-dead_end.png` and
  `screenshots/080-supervised-hybrid-solved.png` show the same 8?8 layout.
  Structured replays include `traces/dead-end.json` and one success for
  every mode, named by its CLI identifier.

A second invocation reused all 800 checkpoints with zero new attempts.
The audit checked rendered revisions, actions, masks, greedy order, seeded
draws, dialogs, exports and protocol identities. The 1,221 protected files
matched their prior SHA-256 hashes. In-memory tensor hashes matched for
both actors. No training, optimizer updates or parameter changes occurred
in this study.

The ordinary suite passed 672 tests with 17 live tests skipped by default.
All 17 passed separately against Chrome. All nine frontend tests passed.
Ruff lint and formatting, pip consistency, Git whitespace checks, ESLint,
TypeScript and the production build passed.
