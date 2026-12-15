# Architecture

The repository uses a `src` layout so package imports resolve from the installed project rather than accidentally depending on the repository root.

- `environment`: validated region layouts, queen state, placement rules, action encoding, and ASCII rendering.
- `solvers`: expert search, bounded counting, and action replay.
- `generation`: seeded planting, connected region growth, uniqueness checks, and canonical layout identity.
- `data`: observable feature encoding, verified policy targets, in-memory sampling, and validation.
- `models`: neural network definitions (future phase).
- `training`: supervised, fine-tuning, curriculum, and reinforcement-learning workflows (future phases).
- `evaluation`: correctness checks and benchmarks (future phases).
- `automation`: browser interaction confined to the local puzzle environment (future phase).
- `utils`: small shared utilities (future phases).

Scripts provide developer entry points and tests verify behavior. Git keeps the placeholders for datasets, checkpoints, experiments, and logs and ignores generated contents.

## Puzzle constraints

Let `R[r, c]` be the region of a cell and let `Q[r, c]` be 1 if the cell contains a queen and 0 otherwise. The sum of `Q` across each row, each column, and the cells of each region is at most 1 during play and exactly 1 at completion. For any two queens, `max(abs(r1 - r2), abs(c1 - c2))` must exceed 1. For example, queens at `(0, 0)` and `(2, 2)` may coexist if their regions differ.

A valid layout has an integer region ID at every cell, exactly N regions on an N-by-N board, and a path of orthogonal steps between any two cells in the same region. A depth first traversal checks this structure. A structurally valid layout can have zero, one, or many solutions.

## Modules and state

- `board.py` validates the layout and owns the state. `PuzzleBoard.regions` is an integer matrix of dense indices assigned in first encounter order. `region_ids[index]` gives the original non-negative integer label. `queens` is a Boolean matrix. Both properties return read-only snapshots. Copies share the private immutable layout and own independent queen matrices.
- `rules.py` builds conflict grids for rows, columns, regions, and eight neighboring cells. The same conflict grids drive placement legality and partial or solved state validation.
- `actions.py` encodes a zero-based cell as `id = row * N + col` and decodes it with `divmod(id, N)`. The flat Boolean mask has shape `(N*N,)`. Entry `id` is true when that placement is legal on the current board. `get_valid_moves()` returns the matching coordinates in row-major order.
- `renderer.py` returns ASCII text with grid indices, original region labels, and markers for queens and optional legal moves.

The board starts empty. `place_queen` checks legality before setting a cell to true. `remove_queen` clears an occupied cell and `reset` clears all placements. Removal is outside the placement action space. Invalid coordinates raise `ValueError` in all cell methods. `can_place` returns false for a conflicting placement at a valid coordinate. Conflicting placements and empty removals raise `ValueError` before changing state.

`status` is `SOLVED` when N valid queens cover all rows, columns, and regions. An unsolved position is `DEAD_END` when its mask has no true entry, and `IN_PROGRESS` otherwise. Removal can reopen either kind of finished position. A legal move respects the immediate constraints. Assessing whether it can lead to a solution or is optimal requires additional reasoning. Future solvers can expand only legal actions, and future learning code can use the region and queen matrices as observations and mask invalid choices before selecting a move.

## Complexity

For side length N, treating region labels as fixed-size values:

| Operation | Time | Extra space |
|---|---|---|
| Normalize and validate layout, including connectivity | O(N²) | O(N²) |
| Build mask or enumerate valid moves | O(N²) | O(N²) |
| Check or place one queen, validate completion, or classify status | O(N²) | O(N²) |
| Remove one queen or encode/decode an action | O(1) | O(1) |
| Count queens or reset | O(N²) | O(1) |
| Copy a board, take a matrix snapshot, or render | O(N²) | O(N²) |

The engine recomputes masks from the matrices. This keeps placement and validation consistent and avoids maintaining cached conflict data after removal or reset. Persistent board state occupies O(N²) space.

## Expert solver (Phase 2A)

`BacktrackingSolver` copies the caller's board once to start a search. Each recursive visit checks for a solved board, reads the existing placement mask, selects one unfilled row, and tries its legal columns in ascending order. It finishes exploring a child before moving to the next column. Each placement is undone when that child returns, including on a counting cutoff. Choosing one row per node partitions the completions by their column in that row. Even when the chosen row varies with the position, each completion has one path.

`RowStrategy.FIRST` selects the lowest unfilled row. `RowStrategy.MRV` selects the unfilled row with the fewest legal candidates and breaks ties by row index. Optional forward checking rejects any position where a required row, column, or region has neither an existing queen nor a candidate. Such a constraint cannot become satisfiable by adding queens, so pruning it preserves solution counts. Candidate coverage is only a necessary condition because future choices can conflict with one another.

`solve` stops at the first completion and returns an independent solved board with an ordered tuple of `ExpertAction(row, col, action_id)` values. Each action belongs to the successful path and adds a queen to the input state. Replaying the tuple reproduces the board. A solved input returns an empty tuple and a solved snapshot. A failed search returns no board and an empty tuple. For future imitation learning, replay can pair each intermediate observation with the expert's next action. This demonstrates a route to a completion. Other routes can also be valid.

`count_solutions(board, limit)` stops at a positive integer cutoff. A result below the cutoff is exact. A result equal to it guarantees at least that many completions. Existence uses limit 1 and uniqueness uses limit 2. A single solved board proves existence. Proving uniqueness also requires ruling out every other completion. `count_with_stats` returns the bounded count, cutoff, and statistics from the same traversal.

| Solve statistic | Counts |
|---|---|
| Nodes visited | Recursive entries, including the root and solved or pruned entries |
| Placements attempted | Child edges explored through legal placements |
| Backtracks | Explored edges whose child subtree returned zero solutions |
| Pruned branches | Visited positions rejected by an enabled forward check |
| Maximum depth | Most new placements on a visited path, with the input at depth zero |
| Forced nodes | Visited positions whose selected row offers one candidate |
| Candidate columns | Candidates offered across selected rows, including any skipped at the cutoff |
| Elapsed seconds | Wall time from search setup through restoration and result snapshot creation, measured with `perf_counter()` |

For board size N and U unfilled rows, a node has at most as many children as unused columns. The tree has O(U!) nodes in the worst case. Each node or attempted placement uses O(N²) engine work, so overall worst-case time is O(N² · U!). In the Phase 2B space review, `_choose_row` releases its full mask, queen snapshot, and temporary coverage arrays before recursion begins. The shared working board and optional region snapshot take O(N²) space. Each frame retains one row's column list of at most O(N) elements over at most U frames. Peak space is therefore O(N² + NU) = O(N²), including temporary grids. MRV and forward checking trade scans per node for possible reductions in node visits.

## Procedural generation (Phase 2B)

1. Randomized backtracking plants a queen per row. It uses a temporary board with row-shaped regions, so the existing placement rules enforce column uniqueness and contact while the region constraint is redundant. Search shuffles legal columns locally and stops at a fixed placement budget.
2. The generator seeds a region at every planted queen. It samples orthogonal frontier edges and assigns an unclaimed cell to the region on the other side of that edge. Seeds stay assigned throughout, so every accepted assignment preserves connectivity and no region can absorb another planted queen. The default for N ≥ 6 delays expansion from a uniformly chosen half of the seeds. After the other regions finish growing, the delayed seeds can reach any remaining pockets. Set `protect_seeds=False` for plain growth or `True` to delay seeds at every size.
3. The engine validates the candidate layout and replays the planted queens. Counting from the empty board uses cutoff two. A zero count after a valid plant is an invariant failure. A count of two means at least two and triggers rejection when uniqueness is required. A count of one is accepted after checking that the expert replay agrees with the plant. The returned board is empty.
4. Batches store the exact canonical keys of accepted layouts and reject equivalent candidates. Each of the eight square symmetries is relabeled by first encounter in row order. The lexicographically smallest sequence, prefixed by the size, is the canonical key. Compact JSON of that integer sequence gives unambiguous bytes for SHA-256. Layout identity ignores seeds, solutions, strategy and timings. Grouping canonical keys across future splits prevents exact symmetry equivalents from leaking across sets. Related layouts and similar placements can still need separate diversity checks.

The generator draws one candidate seed per attempt from a local NumPy RNG. Each candidate uses its own RNG for planting and growth, with fixed ordering of any unordered inputs to sampling. Metadata includes the root seed, candidate seed and stream index, resolved growth mode, and search limits. The result's metrics include board size and solver configuration. For exact replay, use the same code and NumPy version with the stored candidate seed and settings, or replay the same request sequence from the root seed. Wall-clock deadlines can affect how many candidates a batch processes.

An attempt budget bounds the whole batch, and the planting budget applies to each candidate. The optional wall clock limit is checked between candidates. A running solver call can finish past it. The batch reports candidate attempts, valid planted layouts, planting failures, multiple-solution rejections, duplicates, accepted puzzles, elapsed time, and a stop reason. Per-puzzle latency and attempts include preceding rejections since the last acceptance. Batch elapsed time also includes any trailing rejected attempts. The metrics distinguish bounded count statistics from the expert's first-solution statistics. Counts and region sizes describe the puzzle or the selected solver's work without assigning difficulty labels.

For fixed-width labels, growth, structural validation, and canonicalization use O(N²) operations and peak space per candidate. A planting budget of B makes planting O(B · N²) with the current board API. Replaying N planted moves costs O(N³). Bounded counting and expert solving can each take O(N² · N!) time in the worst case. A request with A attempts multiplies the per-candidate bound by A. Storing K accepted boards and keys costs O(K · N²) space. Both searches use recursion with depth at most N. The time bound can be substantial at sizes above the benchmark range.

### Measured generation tradeoffs

The Windows CPU benchmark used seed 42 + size, a target of 20 distinct unique puzzles, and at most 500 attempts or five seconds per size. Generation grouped 4×4 and 5×5 under plain growth and used delayed seeds for 6×6–8×8. It accepted 20 at each size in 27, 76, 36, 80, and 119 attempts respectively. Under plain growth at all sizes, the 6×6, 7×7, and 8×8 runs accepted 15, 4, and 0 in 500 attempts each. Delayed seeds favor singletons and can produce disproportionately large neighboring regions. Sampling remains biased toward layouts that this growth process produces and the uniqueness filter accepts.

On 25 matched irregular fixtures with three repeats and count cutoff two, the median times for first row, MRV, and MRV with forward checking were 4.786, 4.447, and 3.131 ms. Median visited nodes were 34, 31, and 20 respectively. This supports the MRV and forward checking default for these fixtures. Timings vary by machine and run. These small batches measure feasibility for prototypes and provide no estimate for production dataset throughput or diversity.

## State encoding and policy samples (Phase 3A)

A neural network needs numeric arrays as input. Schema version 1 preserves the board's spatial structure as a C-contiguous `float32` array of shape `(10, N, N)`, with no padding. The channel indices are stable through `FeatureChannel`. All values are binary.

| Channel | Meaning of 1 |
|---:|---|
| 0 | A queen occupies this cell |
| 1 | The engine permits a placement at this cell |
| 2 | This cell's row contains a queen |
| 3 | This cell's column contains a queen |
| 4 | This cell's region contains a queen |
| 5 | One of the eight immediately neighboring cells contains a queen |
| 6 | The top edge crosses into another region or leaves the board |
| 7 | The bottom edge crosses into another region or leaves the board |
| 8 | The left edge crosses into another region or leaves the board |
| 9 | The right edge crosses into another region or leaves the board |

Features use region equality and occupancy, so renaming region IDs preserves the tensor. Directional boundaries agree across neighboring cells and stop at the edge. Rotations or reflections move the cell values and remap directional boundary channels. Quarter turns also swap row and column occupancy. The flat legal mask follows row-major action IDs and matches channel 1.

`VerifiedSolution` replays the supplied action order and checks uniqueness from the empty layout once per prepared puzzle. It uses the same boundary for a hand-authored fixture or generator output, since a generator's playable board can be modified by its owner. Samples reuse this immutable verified context. If a partial board has placements P within the unique solution S, each member of S minus P is legal and can still complete S. The policy target uses two Boolean masks and a `float32` distribution, all of length N². Its mass is 1 divided by the number of remaining solution queens at each correct action and zero elsewhere, including legal moves that would prevent completion. A terminal state has no policy target.

An expert trajectory starts empty, records a sample before each expert move, and finishes solved after N samples. Its next expert action is a separate label for single-action behavioural cloning. The multi-action target supports all valid next choices. Random and stratified subsets omit the expert label because those states may occur outside the recorded order.

For N solution queens, each subset is a bitmask, and excluding the full mask leaves 2^N−1 states. Uniform subset sampling reserves the empty state if requested and available, then samples remaining ranks without replacement using a local seed. Stratified sampling has capacity C(N, d) at depth d, less any exclusions. It assigns one slot per available depth in rounds from shallow to deep. A depth drops out when it reaches capacity, so later rounds redistribute its slots. Combination ranks let it select states without creating the full power set. Both methods raise a capacity error if the request exceeds the available distinct states.

`TrainingSample.features` is the model input. The target arrays and expert action are supervision. Counts, sampling method, and identity are bookkeeping. The encoder receives only a `PuzzleBoard`. Validation checks the array schema, mask relationships, uniform probabilities, counts, and optional expert action. With a board supplied, validation also checks the encoded planes and state identity against the observation.

State identity includes the canonical puzzle fingerprint, a digest of the oriented normalized layout, and sorted placed action IDs. It distinguishes placements within the same orientation and distinguishes rotated layouts whose oriented partitions differ. The subset samplers accept already seen IDs as exclusions. A merge can also deduplicate with trajectory samples listed first to retain their expert actions. Future splits should group by canonical puzzle fingerprint before expanding states or augmentations. The fingerprint belongs in grouping metadata.

A future fully convolutional PyTorch policy can consume these spatial planes and score one action per cell. Size-specific batches can preserve the unpadded representation. A future reinforcement learning environment can reuse the observable encoder and legal mask. Training on solution-consistent states alone does not teach recovery from incorrect moves. State counts and distributions also depend on the chosen puzzles and sampling method.

### Encoding benchmark

The CPU benchmark used three fixed-seed unique puzzles per size and 15 timed passes. It measured generation and one-time solution verification separately. Across 4×4–8×8, median encoding time was 0.107–0.128 ms, target generation 0.072–0.080 ms, and board-aware validation 0.368–0.438 ms per state. A full trajectory took 1.693–3.669 ms and twelve stratified samples took 5.691–7.322 ms per puzzle in that run. Raw payload is 46N² bytes per sample, excluding Python objects and storage overhead.
