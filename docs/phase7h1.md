# Phase 7H.1 | Neural-guided search

The search package extends an empty or partially filled `PuzzleBoard`. The two
frozen actors order legal placements. Only the board decides legality and verifies
a completion. V2-D remains the greedy deployment reference. RL-P2 is the frozen
seed-42 cycle-60 candidate. This implementation check makes no deployment selection.

## Use

From the repository root in the existing PowerShell environment, run

```powershell
.\.venv\Scripts\python.exe scripts/demo_neural_search.py --strategy classical
.\.venv\Scripts\python.exe scripts/demo_neural_search.py --model RL-P2 --strategy beam --width 4
.\.venv\Scripts\python.exe scripts/demo_neural_search.py --strategy top_k --k 2 --trace
$env:OMP_NUM_THREADS='2'
.\.venv\Scripts\python.exe scripts/smoke_neural_search.py
```

The demo accepts the same JSON as `predict_puzzle.py`. Its default fixture is
the corrected 4×4 puzzle. For library use with `src` on the Python path, load
once and reuse the policy across calls.

```python
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.search import Limits, Policy, SearchConfig, Status, search

board = PuzzleBoard([[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]])
board.place_queen(2, 0)
actor = Policy.load("V2-D")  # or Policy.load("RL-P2", "cuda")
config = SearchConfig("hybrid", limits=Limits(expanded=500, seconds=2), trace=True)
result = search(board, config, actor)
if result.status == Status.SOLVED:
    print(result.actions)
reference = search(board, SearchConfig("classical"))
```

`Policy.load` pins each export by SHA-256 of its checksum manifest. The existing
loader verifies each file, schema, model configuration, strict tensor restoration
and tensor fingerprint. It loads weights only, disables gradients and selects
evaluation mode. Search uses inference mode and constructs no optimizer.
`Policy.rank(board, observation, mask)` accepts the existing schema-1 array and
flat engine mask or computes them from the board. Supply the observation for
this exact layout. The wrapper checks occupancy and legality. For batches,
`rank_batch` takes homogeneous encoder outputs and reads their legal plane.
Candidate records contain row-major ID, raw logit and masked probability.
Descending logits break ties by lower ID. A terminal mask yields no candidates.

The only policy inputs are observable features. No reference coordinates,
expert advice or value predictions enter these decisions. Search copies the
board, adds queens and replays the final path from the original placements.
Every returned solution passes `is_solved()`. A solved input has an empty path.
Other outcomes also return no actions, so always inspect the status.

## Strategies and guarantees

| Strategy | Candidate rule | Exhaustion without a budget stop |
|---|---|---|
| `greedy` | Take one highest-ranked move and never backtrack | Restricted |
| `top_k` | Depth-first search (DFS) over the best k legal moves at each node | Restricted |
| `full` | DFS over all legal moves in neural order | Proof |
| `beam` | Expand one depth together, retain at most width distinct children | Restricted |
| `hybrid` | Choose a minimum remaining values (MRV) row and rank that row by the actor | Proof unless k is set |
| `classical` | Same MRV and forward checking, ascending columns, no inference | Proof |

DFS follows one branch to completion or failure. On failure it backtracks to
the parent and tries the next candidate. Top-1 follows the greedy path but
can unwind failed edges. Top-k can exclude every solution move. A restricted
failure always returns `RESTRICTED_SEARCH_EXHAUSTED`, even on an empty mask.

For full DFS, each solution extending the current board contains a legal next
queen. The engine forbids sharing a row, column or region and touching in any
direction. Distant diagonals are allowed. Adding queens can only remove options.
For MRV, every completion must cover the chosen unfilled row. The expert
solver's shared row selector breaks count ties by lowest row. It rejects a
state if some row, column or region has neither a queen nor any legal cell.
These checks are sound, so trying all remaining candidates suffices. Depth
is finite. Given valid boards, finite logits and enough time, stack and memory,
exhaustion of these complete methods establishes `PROVEN_UNSOLVABLE` for
the supplied prefix.

Beam uses the sum of natural logs of masked move probabilities. Zero, including
FP32 underflow, contributes negative infinity. Ties favor the lexicographically
smaller action sequence. Keep the best path to each occupancy **before** width
pruning, then materialize only retained boards. All boards in a layer have
the same number of queens. A path score measures the likelihood of one move
order. It neither sums probability over permutations nor estimates the chance
of eventual completion. Even width 8 can discard a required prefix.

## Identity, budgets and measurement

Each call owns its oriented layout, board size, policy and configuration. Within
that namespace an unbounded Python integer with bit `row*N + col` set for each
queen is an exact key including prefills. Distinct placement orders coalesce.
There is no symmetry reduction or sharing across calls. The DFS transposition
table remembers fully exhausted states under the current candidate rule.
Interruptions unwind before pending entries are inserted. The table stops
accepting new keys at capacity, so a small table may repeat work. Zero disables
it. Beam requires per-layer deduplication independently of this DFS setting.

`Limits()` defaults to unlimited. Each numeric counter is checked before the
operation. Reaching a cap is allowed. A request beyond it stops with
`BUDGET_EXHAUSTED` and the field name in `budget`. Limits also apply to
classical search. The capacity is a storage setting and never aborts search.

- **Expanded** counts unsolved nodes admitted for processing, including dead
  ends and failed forward checks. A solved leaf costs no expansion.
- **Generated** counts proposed child edges before deduplication and beam
  width pruning, excluding the root and moves removed by a rank cutoff.
  Unique states count the root and distinct proposed occupancies.
- **Backtracks** count returns from failed DFS children, including a final
  unsuccessful unwind. Greedy, duplicates skipped before descent and beam
  discards do not backtrack. Pruned counts dead or forward-rejected nodes plus
  individual rank and width discards. Duplicate eliminations are separate.
- **Evaluations** count live rows submitted to the network. A forward call can
  cover several beam rows. A whole pending batch must fit. Unique evaluations
  count distinct submitted keys. The optional per-call policy cache looks up
  each requested ranking, including empty masks. Hits bypass encoding and
  inference. Misses on empty masks require no forward call.
- **Depth** counts new placements from the initial board through generated
  children. Maximum frontier counts active DFS stack nodes including the root
  or retained beam layer size, excluding temporary proposals.
- **Seconds** use monotonic `perf_counter` from search setup through replay.
  Checks are cooperative, including before counted work, after inference
  and before publishing the outcome. A running kernel or sort may overrun.
  Loading, warmup and serialization are outside search timings. Timing stops
  can vary. For reproducible paths use count limits and fixed device, batch
  and precision settings. CUDA requests deterministic cuDNN convolutions
  with the caller's TF32 preference. Floating-point rankings near ties may
  differ between backends.
- **Trace** defaults off. Enable it to inspect expansion, rankings, placements,
  rejections, backtracks, duplicates, success and budget events by relative path.

### Cost

Let d be remaining rows, b at most N² legal actions, F the cost of one actor
evaluation and U the number of reachable occupancies. Encoding and board
operations cost O(N²). Ranking costs O(F + b log b) after encoding. Greedy
takes at most d decisions. Top-k can visit O(k^d) nodes for k > 1, or O(d)
for k = 1. Unrestricted DFS without reuse can visit O(b^d) nodes. With a full
table each occupancy expands at most once, with up to b proposals per expansion.
MRV has at most N choices per level and at most d! complete column orders.
Beam width w makes at most dw state evaluations and sorts up to wb proposals
per layer in O(wb log(wb)) time.

DFS keeps O(d(N² + b + d)) board, action and path elements on its active stack.
Beam holds O(wN²) board elements plus up to O(wb) proposals with O(d) path
elements each. Exact distinct-state telemetry uses O(U) keys in the worst
case regardless of table capacity. Each key needs up to N² bits. A ranking
cache can store O(Ub) candidates. Traces grow with events and rankings.
Use generated-node limits to bound explored state growth.

## Development smoke measurements

The script saved `protocol.json` before searching. It used the lowest five
v1.0 validation puzzle indices per size from 4 through 8 via `PuzzleSource`.
Only validation geometry was decoded. Test shards and v1.1 stayed closed.
Each of the 13 configurations used all 25 boards once. Each search allowed
1,000 expansions, 5,000 generated nodes, 512 neural evaluations, 1,000
backtracks, 10 seconds and 1,000 table entries. Neural caching was on,
tracing off. Python, NumPy and PyTorch seeds were 42. CPU FP32 used two
threads on Windows with one warmup ranking per actor and size.

All 325 runs completed within budget. All 21 failures were restricted.
The table includes failures in means, medians and linear-interpolated P95.
Backtracks and neural evaluations are totals.

| Method | Solved / 25 | Expanded mean / median | Backtracks | Evaluations | Median / P95 ms |
|---|---:|---:|---:|---:|---:|
| V2-D greedy | 18 | 6 / 6 | 0 | 143 | 5.09 / 8.21 |
| RL-P2 greedy | 18 | 6 / 6 | 0 | 143 | 5.25 / 9.90 |
| V2-D top-2 | 24 | 11.12 / 6 | 135 | 241 | 6.47 / 26.43 |
| RL-P2 top-2 | 24 | 11.24 / 6 | 138 | 240 | 4.87 / 22.38 |
| V2-D top-3 | 25 | 13.68 / 6 | 192 | 278 | 5.02 / 31.50 |
| RL-P2 top-3 | 25 | 11.60 / 6 | 140 | 235 | 4.94 / 23.79 |
| V2-D beam 4 | 23 | 21 / 21 | 0 | 501 | 12.10 / 20.62 |
| RL-P2 beam 4 | 22 | 21 / 21 | 0 | 499 | 11.51 / 18.95 |
| V2-D full | 25 | 40.68 / 6 | 867 | 786 | 5.97 / 153.90 |
| RL-P2 full | 25 | 24.92 / 6 | 473 | 475 | 5.33 / 67.28 |
| V2-D hybrid | 25 | 7.72 / 7 | 43 | 165 | 5.58 / 10.58 |
| RL-P2 hybrid | 25 | 7.56 / 6 | 39 | 163 | 5.78 / 16.62 |
| Classical MRV | 25 | 15.24 / 13 | 231 | 0 | 1.44 / 3.59 |

The matrix took 3.38 s. Setup through fingerprint verification took 3.49 s
after imports. Peak process working set through verification was 508.46 MiB,
including Python, libraries and both actors. Deduplication eliminated 3,072
proposals before another ranking. The cache had **0 hits in 4,509 lookups**.
Tests separately exercise reuse with the DFS table disabled. V2-D beam used
148 calls for 501 evaluations. Classical MRV had the lowest median latency
here despite expanding more nodes on average than hybrid. The full DFS
latency tail illustrates how an early wrong turn can dominate cost.

On validation index 837 (6×6), RL-P2 greedy reached a dead end after
`28, 5, 20, 9, 31`. Top-2 DFS revisited the prefix `28, 5`, chose 15
instead of 20 and solved with `28, 5, 15, 32, 7, 18` after seven backtracks.

The local `experiments/phase7h1/` directory holds the protocol, detailed
`results.json` and `summary.csv`. All 304 saved solutions replayed, all
50 greedy trajectories matched portable inference and all 25 classical
paths matched the expert solver. Both actor fingerprints were unchanged.
This deterministic convenience sample checks implementation. It cannot
establish a deployment winner or estimate independent benchmark performance.
