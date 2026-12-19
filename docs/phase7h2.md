# Phase 7H.2 | Search benchmarking and deployment selection

The study compares frozen V2-D and RL-P2 rankings against classical MRV.
All searches start with an empty board. The policy sees only observable
state and the engine's legal mask. Every returned path is replayed through
the engine against the original board. The runner uses no optimizer.

## Reproduce or resume

Run from the repository root with the existing environment.

```powershell
.\.venv\Scripts\python.exe -u scripts\benchmark_search.py
```

The runner freezes `protocol.json` before the matrix and atomically
checkpoints each configuration in `experiments/phase7h2/progress/`.
Rerun the same command to reuse matching configuration records and
continue from the next unfinished configuration. An evaluation
configuration that fails unexpectedly is retained for investigation.
The main CSVs contain every scheduled attempt. The independent benchmark
is frozen locally under `datasets/v1.2_search/` and marked consumed.

## Measurement and selection

The 17 development configurations each attempt the same 500 v1.0
validation puzzles. The sizes 4 through 8 contribute 40, 60, 100, 150
and 150 puzzles. Each strategy runs with a 2-second cooperative deadline
and again with count limits alone. Each run allows 10,000 expansions,
50,000 generated edges and 10,000 neural state evaluations, with up to
10,000 entries in the DFS exhausted-state table. The generated and
evaluation limits also bound unique-state tracking and ranking-cache
growth. These limits apply per search, even in the two-stage cascade.

One expansion admits one unsolved state, including a dead end or a
state rejected by forward checking. A solved leaf costs no expansion.
Generated edges include proposals before deduplication or beam width
pruning. Maximum frontier measures DFS stack occupancy or retained beam
width. Backtracks count failed DFS returns. Beam width discards appear as
pruning, so beam backtrack counts cannot measure pruning effort. In the
cascade, unique states and evaluations sum the per-stage counts, which can
include the same occupancy in both stages. CPU process memory is the
cumulative resident working-set peak at each reporting point.

The existing classical and hybrid MRV searches use the same row selector,
forward checks, legal candidate set, and DFS accounting. Classical orders
those candidates by column. Hybrid ranks them with the actor. A completed
search can stop at a different point in the same underlying tree. Full
neural DFS can choose among legal placements across all rows, which makes
it a different tree. Ranking time includes the resident network call,
masked scoring, transfers where applicable and legal-score ordering.
End-to-end latency includes encoding, search and external engine replay.
Load, warm-up, CSV writes and replay visualization are outside that timer.

Development candidate selection prefers eligible solvers with at least 99%
verified completion, zero invalid actions, all solutions verified, median
CPU latency under 500 ms and P95 under 2 seconds. The order within each
pool is higher solve count, lower P95, lower median and lexical name. If
a pool misses the targets, its best observation is still reported. Both
neural artifacts use the existing portable loader.

The runner freezes the four development choices, existing reference
policies, limits and fallback rules before generating the independent
benchmark. The independent generation uses a different seed with the
same size quotas and per-size growth mixture as v1.1. Canonical
fingerprints exclude prior v0.1, v1.0 and v1.1 identities. The Phase 6A
pool fingerprints are covered by the v1.0 inventory. Each generation
group is reproduced from its seed. The engine checks layout structure
and orthogonal connectivity, and the expert solver counts solutions up to
two. The benchmark is closed to training, tuning and selection once
evaluated.

Individual solve rates have Wilson intervals. Paired percentile intervals
use 10,000 puzzle draws stratified by size. Solve and time differences
include failures. The deterministic count pass supplies the main effort
comparison. The practical pass supplies the main latency comparison.
Secondary strategy comparisons are exploratory. Repeated device timing
samples stay outside puzzle-level inference.

## Development results

| CPU strategy | Verified / 500 | Median ms | P95 ms | Expanded nodes with count caps |
|---|---:|---:|---:|---:|
| Classical MRV | 500 | 2.16 | 4.48 | 9,121 |
| V2-D greedy | 360 | 6.09 | 7.94 | 3,304 |
| V2-D top-2 DFS | 461 | 7.00 | 27.98 | 5,727 |
| V2-D top-3 DFS | 489 | 7.18 | 48.58 | 7,910 |
| V2-D beam 2 | 384 | 11.20 | 15.17 | 6,097 |
| V2-D beam 4 | 426 | 14.54 | 19.47 | 11,715 |
| V2-D beam 8 | 457 | 20.77 | 28.91 | 22,929 |
| V2-D full DFS | 494 | 7.17 | 238.86 | 53,504 |
| V2-D hybrid MRV | 500 | 7.83 | 14.99 | 4,779 |
| RL-P2 greedy | 359 | 6.30 | 8.50 | 3,304 |
| RL-P2 top-2 DFS | 460 | 7.40 | 32.48 | 5,867 |
| RL-P2 top-3 DFS | 489 | 7.51 | 49.83 | 8,139 |
| RL-P2 beam 2 | 380 | 11.45 | 15.37 | 6,101 |
| RL-P2 beam 4 | 429 | 15.59 | 21.06 | 11,715 |
| RL-P2 beam 8 | 469 | 23.15 | 31.85 | 22,929 |
| RL-P2 full DFS | 492 | 7.54 | 266.57 | 63,986 |
| RL-P2 hybrid MRV | 500 | 8.25 | 16.12 | 4,795 |

Full DFS had six V2-D and eight RL-P2 deadline stops. The count-only pass
completed all 500 for both actors. Moving from top-2 to top-3 added
28 V2-D and 29 RL-P2 solves, increasing latency and expansions. Wider
beams improved observed completion for both actors. V2-D hybrid reduced
deterministic expansions by 47.6% and backtracks by 74.7% versus classical
MRV. RL-P2 hybrid reduced them by 47.4% and 74.4%. The V2-D hybrid ranking
calls took 2.90 seconds in the practical pass and its median end-to-end
latency was 3.6 times classical's on this host.

| Selection pool | Frozen candidate | Development target met |
|---|---|---|
| A · model-only | V2-D greedy | No, 72.0% completion |
| B · bounded neural | V2-D top-3 DFS | No, 97.8% completion |
| C · complete neural | V2-D hybrid MRV | Yes |
| D · overall | Classical MRV | Yes |

The optional neural-first cascade solved 489 puzzles neurally, invoked
classical MRV 11 times and recovered all 11. Its median and P95 were
8.73 ms and 62.04 ms. The neural attempt has 0.5 seconds. On restricted
or budget exhaustion, classical MRV restarts from the original board
with the time remaining in the 2-second window. Unexpected errors and
proof failures require investigation. Deadlines are cooperative.

The [deployment profile](../configs/search/phase7h2.json) can drive the
existing search API directly. Use one resident V2-D actor if a neural
mode is enabled.

```python
from pathlib import Path

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.search import Limits, SearchConfig, search

profile = read_json(Path("configs/search/phase7h2.json"))
limits = Limits(**profile["limits"])
result = search(board, SearchConfig(**profile["default_solver"], limits=limits))
```

## Independent results

| Frozen strategy or reference | Verified / 500 | Median CPU ms | P95 CPU ms |
|---|---:|---:|---:|
| Classical MRV | 500 | 2.24 | 4.62 |
| V2-D hybrid MRV | 500 | 8.68 | 16.52 |
| V2-D top-3 DFS | 482 | 8.07 | 42.86 |
| V2-D greedy | 372 | 6.92 | 10.38 |
| RL-P2 greedy | 374 | 7.33 | 10.55 |
| V2-D top-3 DFS with classical fallback | 500 | 8.41 | 46.22 |

Each 500/500 result has a Wilson 95% interval of 99.24%–100%.
The cascade made 18 classical calls and recovered 18 puzzles. Its total
attempt time was 6.87 s. Classical MRV alone took 1.25 s across 500 trials.
Hybrid expanded 4,638 nodes and backtracked 1,328 times, compared with
8,916 expansions and 5,606 backtracks for classical. The selected
default remains CPU classical MRV. The optional cascade exposes neural
success and fallback recovery as separate outcomes.

## Paired comparisons and resource measurements

V2-D hybrid's mean paired development reduction was 8.68 expansions per
puzzle (95% interval 7.91–9.48 fewer). Its mean practical latency was
6.00 ms higher (5.76–6.25 ms higher). The RL-P2 hybrid showed the same
tradeoff with 8.65 fewer expansions (7.82–9.49 fewer) and 6.50 ms more
latency (6.24–6.78 ms more). The RL-P2 minus V2-D solve differences were
−0.2 percentage points for top-2 (−2.0 to +1.6) and 0.0 for top-3
(−1.2 to +1.2). RL-P2 gained 2.4 points at width 8 and tied hybrid's
500 verified completions. These exploratory results give no consistent
RL search advantage. Independent greedy differed by +0.4 points for
RL-P2 (−2.4 to +3.2).

The cache comparison alternated on and off across repeated runs of four
validation boards per size for each full DFS, hybrid and beam-8 case.
The cache had zero hits in 10,221 lookups with state deduplication active,
and observed search paths matched across settings. The cache therefore
saved no ranking calls in this sample. The deployment profile keeps the
tested settings for its neural options.

Device measurements used pre-encoded observations from sizes 4, 6 and 8,
five warmups and 30 repetitions per actor, device and batch shape.
Representative latency is the median of the six configuration medians.
For single-state ranking, CPU took 0.81 ms and CUDA took 1.48 ms.
At batch eight, CPU took 0.30 ms per state and CUDA took 0.23 ms per state.
Fresh-process first-ranking medians across the two actors were 1.60–1.69 ms
on CPU and 238.90–264.46 ms on CUDA, after weight loading. CUDA peaked at
2.07 MiB allocated and 4.00 MiB reserved as reported by the PyTorch
allocator. These figures exclude CUDA context and driver allocations.
Use CPU for the local interactive path. CUDA improved batched ranking
throughput in this microbenchmark and was evaluated separately from
end-to-end solver latency.

The optional delayed-growth study accepted 20/20 verified 9×9 layouts
in 484 attempts and 20/20 verified 10×10 layouts in 746 attempts.
Classical and V2-D hybrid solved all 40. Top-3 solved 19/20 at 9×9
and 20/20 at 10×10. These development observations are separate from
the deployment decision and independent results.

## Run and integrity

The complete run took 539.3 seconds. Development practical, development
count-only and independent matrix times were 159.0, 208.0 and 26.5
seconds respectively. Main attempts recorded zero invalid placements,
unexpected errors or proof failures. The process peaked at 883.1 MiB
resident working set through verification. Integrity verification
checked 1,032 historical files by content and 79 sealed files by
metadata, alongside both portable actors and in-memory tensor fingerprints.

The offline report is `experiments/phase7h2/search_benchmark.html`.
Its summary rows are reconciled against the saved CSVs. The JavaScript
was exercised across all views, a size filter and the replay controls
in Node with a simulated DOM. Visual browser rendering remains unverified.

