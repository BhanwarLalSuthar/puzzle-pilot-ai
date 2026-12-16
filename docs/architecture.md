# Architecture

The repository uses a `src` layout so package imports resolve from the installed project rather than accidentally depending on the repository root.

- `environment`: validated region layouts, queen state, placement rules, action encoding, and ASCII rendering.
- `solvers`: expert search, bounded counting, and action replay.
- `generation`: seeded planting, connected region growth, uniqueness checks, and canonical layout identity.
- `data`: observable feature encoding, verified policy targets, sampling, dataset integrity, and PyTorch loading.
- `models`: PuzzlePilot-Net V1 and legal action masking.
- `training`: supervised, fine-tuning, curriculum, and reinforcement-learning workflows (future phases).
- `evaluation`: observable placement baselines, rollout metrics, and dataset quality.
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

## Versioned datasets (Phase 3B)

The build uses a versioned JSON configuration. Output paths are relative to the working directory unless absolute. Attempt and optional runtime limits apply per size. Runtime is checked between candidates and can cut off a request differently across machines. The pilot uses the attempt bound alone. If any size falls short, the builder reports all observed counts, removes its staging directory, and publishes no dataset. It never substitutes another size.

The master seed is hashed with a purpose string and stable identifiers. A size's candidate stream depends on its size. Split priority depends on size and canonical fingerprint. A puzzle's sample seed depends on size and canonical fingerprint. Configuration key order and the presence of other sizes do not consume randomness from those streams. Python, NumPy, Git provenance, and effective configuration are recorded. To reproduce an exact build, use the same source and dependencies. Archive bytes, timestamps, and timings can vary across builds.

The generator eliminates duplicate canonical fingerprints before sampling. The splitter ranks canonical puzzles separately at each size. It floors each split's exact quota, then distributes remaining slots to the largest fractional remainders. Ties go to train, validation, then test. Each puzzle's samples stay in that one split, including symmetry-equivalent layouts. The builder can import an existing verified dataset with `--preserve-assignments`. It retains those layouts and splits, excludes their fingerprints from new generation, and fills free slots. If existing assignments exceed the requested quotas, it rejects the expansion. Retained puzzles are sampled under the new config, so keeping splits does not guarantee keeping identical states across versions. Independently built versions can have overlapping puzzles and can assign them differently.

The build holds puzzle metadata and one split-and-size numerical shard at a time. Each shard is a compressed NPZ loaded with `allow_pickle=False`. Zero-count splits still get correctly shaped empty files. The arrays are:

| Name | Dtype | Shape for K samples |
|---|---|---|
| `features` | float32 | K × 10 × N × N |
| `legal_action_masks` | bool | K × N² |
| `correct_action_masks` | bool | K × N² |
| `target_distributions` | float32 | K × N² |
| `puzzle_indices` | int64 | K |
| `placed_queen_counts` | int32 | K |
| `expert_action_ids` | int64 | K, with −1 for an unavailable label |
| `state_ids` | 64 ASCII bytes | K, with SHA-256 of the oriented state identity |

`puzzles.jsonl` keeps the indexed region layouts, canonical IDs, split assignments, seeds, generator settings, solver statistics, and sampling settings. Verified solution action IDs are in the separate `audit` field. A future PyTorch input pipeline can group shards with the same board size and use only `features` as model observations. Mask and target arrays support supervision, while the remaining arrays and JSONL support grouping, analysis, or auditing.

`manifest.json` records quotas, observed counts, schemas, status, file sizes, provenance, and the semantic fingerprint. `checksums.json` hashes the manifest and each data artifact and excludes its own bytes. The semantic fingerprint hashes canonical JSON for the ordered puzzle assignments, oriented layouts and audit actions, plus names, shapes, dtypes and decoded array bytes from shards in size and split order. It excludes timestamps, configuration paths, runtimes, and archive headers. A sibling temporary directory holds artifacts while the builder performs deep verification. A completed dataset is published by rename to a new path.

The verifier checks bytes and structure from disk, cross-checks metadata references and statistics, and recomputes the content fingerprint. Deep mode reruns the solver from each empty puzzle and independently reconstructs every observed placement state. It compares recomputed features, masks, and probabilities to the stored arrays. Failure messages identify the artifact, puzzle, or sample.

### Pilot observations

Pilot v0.1 contains 100 puzzles and 1,200 samples at each size from 4×4 to 8×8. Its 15 compressed NPZ files occupy 619,114 bytes, compared with 10,992,000 bytes of decoded array payload. All 500 puzzles and 6,000 states passed deep verification after publication.

Uniform legal-action correctness is the average of each state's correct action count divided by its legal action count. In this pilot it was 67.8%, 58.9%, 54.4%, 48.1%, and 40.8% for sizes 4–8. Overall, 15% of states had one legal action, 25.3% had every legal action correct, and 74.7% offered multiple legal actions including an incorrect option. The baseline varies with depth, including 17.7% for empty states and 100% at depth seven, which only contains 8×8 states.

Puzzles with a singleton region accounted for 30% at size 4, 61% at size 5, and 100% at sizes 6–8. The latter sizes use delayed seed expansion. Size and growth method vary together in the pilot, so the observed shift should motivate matched comparisons at the same size during Phase 3C. The statistics describe the data and do not define difficulty levels.

## PyTorch loading and evaluation (Phase 3C)

`PuzzleDataset` maps an integer index to a CPU sample in one split. It can filter board sizes and run structural or deep verification before loading. A dataset keeps a bounded least-recently-used cache of decompressed NPZ shards, with five slots by default. Each returned tensor comes from a copy of its sample row, so changing it leaves the cached data intact. JSON references and the expert action sentinel `-1` remain metadata and supervision. For larger archives, compressed NPZ requires decompression at the member level and cannot directly memory-map a row. Consider smaller shards or a memory-mapped representation if worker memory or repeated decompression becomes a bottleneck.

The size-grouped batch sampler yields index lists within a single side length. PyTorch collates those samples into `(B, 10, N, N)` features and `(B, N*N)` masks and distributions. Training shuffles indices within each size and shuffles the batch order across sizes. Call `set_epoch(epoch)` on the training batch sampler to change the deterministic order. Validation and test keep fixed ordering. With `drop_last=False`, each index appears once, including remainders per size.

Windows starts workers with spawn. Executable scripts use main guards, and each worker starts with an empty per-process cache and produces CPU tensors. Persistent workers retain that cache between epochs. Prefetching requires a positive worker count. `transfer_batch` moves only the features, legal mask, correct mask, and target distribution in a current batch. The future model receives only the features. Pinned host pages can improve asynchronous CUDA copies, but pinning and startup have costs. The benchmark synchronizes transfers and measures those separately from CPU epochs.

The RTX A500 demo loaded 4,800, 600 and 600 rows for train, validation and structural test checks. For one batch of 32 at every size, CUDA values and dtypes matched CPU exactly. Smoke-test peak allocation ranged from 28,672 to 100,864 bytes, including simple tensor checks. Allocated and reserved memory both returned to zero after release. The 32-row, zero-worker, unpinned configuration reached 114,455 steady samples/s with a 5.11 ms cold first batch in the measured run. At the same settings with two persistent workers, it reached 63,112 samples/s with a 1.87 s cold first batch. These figures describe loading and transfer only.

### Evaluation protocol and findings

The policies receive an observation with the region matrix and the legal placement mask. Random selects uniformly. First chooses the lowest legal row-major ID. Singleton-first chooses the lowest legal singleton cell, and forced-move-first chooses the lowest legal cell that is the only candidate for its row, column, or region. The latter two fall back to uniform legal choice. Exact action scoring averages correctness over the policy's support using the gold mask after determining that support.

Exploratory quality and action reports open label-bearing shards only for train and validation. A nontrivial decision has both correct and incorrect legal options. A singleton region contributes exactly one solution queen by definition. The train-plus-validation analysis found that 37.6% of solution queens belonged to singleton regions and 64.5% of states still had a legal singleton move. At size 8, 92.9% of states offered such a move. This gives observable shortcuts predictive power. Report size, depth, and singleton groups separately.

Complete episodes start from empty validation boards. Each policy acts until the engine records a solved or dead-end state. A policy error is reported separately. An incorrect but legal action does not terminate an episode early. There were 50 distinct validation puzzles, with 50 seeded episodes per puzzle for policies with a random fallback and one for deterministic first-legal. The measured validation action accuracy / full solve rates were 53.79% / 2.56% random, 61.17% / 4.00% first, 87.64% / 17.72% singleton-first, and 97.16% / 68.72% forced-move-first. Repeated episodes estimate policy variation on the same small group of puzzles.

The matched experiment used 300 candidates per mode and size across seeds 42 and 43. Standard growth accepted 11, 2, and 0 unique puzzles at sizes 6, 7, and 8. Delayed growth accepted 182, 71, and 62. Delayed accepted puzzles had mean singleton counts of 3.05, 3.08, and 4.08 and every accepted puzzle had a singleton. The standard 8×8 arm provided no accepted distribution to compare. Future dataset work can measure alternative growth mixes and reserve evaluation slices without an available singleton action. Keep the production generator setting fixed until diversity and acceptance have been evaluated together.

## PuzzlePilot-Net V1 (Phase 4)

```mermaid
flowchart TD
    A["Observed features (B, 10, N, N)"] --> B["3×3 Conv → GroupNorm → ReLU (B, 64, N, N)"]
    B --> C["Four residual blocks (B, 64, N, N)"]
    C --> D["1×1 linear convolution (B, 1, N, N)"]
    D --> E["Row-major raw logits (B, N²)"]
    E --> G["Legal logits, probabilities, or action"]
    F["Engine legal mask (B, N²)"] --> G
```

Trainable convolution weights mix input channels over neighboring cells. Reusing those weights at each grid position keeps the parameter count independent of board size. Stride one and padding one preserve the spatial dimensions of each 3×3 convolution. The 1×1 head combines the learned channels into a scalar at each cell. Its flattened index is `row * N + column`. The forward method takes only the observable features and emits raw logits.

Each block computes `ReLU(x + F(x))`, where `F` contains two 3×3 convolutions with their own GroupNorm layers and a ReLU after the first normalization. The residual path adds the original information and provides a shorter route for gradients. GroupNorm normalizes groups of channels and spatial cells per example and learns a scale and offset per channel, so the architecture supports batch size one. ReLU clips negative activations to zero. The four blocks own independent parameters.

Kaiming normal initialization scales the stem and trunk weights for ReLU. GroupNorm scales start at one and offsets at zero. The linear head uses Xavier uniform with unit gain and a zero bias. Construction uses a local seeded CPU generator and restores the CPU random state used by the layer constructors. The checked-in configuration uses seed 42. Forward passes reuse these parameters. A diagnostic scalar made from legal raw logits produced finite gradients through the stem, all blocks, and the head. The parameters matched their original values after backward and the gradients were cleared.

| Trainable layer | Calculation | Scalars |
|---|---|---:|
| Stem convolution | 10 × 64 × 3 × 3 | 5,760 |
| Eight residual convolutions | 8 × 64 × 64 × 3 × 3 | 294,912 |
| Nine GroupNorm layers | 9 × 64 × 2 | 1,152 |
| Policy convolution and bias | 64 × 1 + 1 | 65 |
| Total | | 301,889 |

Raw float32 parameters consume 1,207,556 bytes (about 1.15 MiB). Legal masking sets illegal logits to negative infinity. Softmax of finite legal logits normalizes over the remaining cells and gives illegal cells exactly zero probability. All-illegal rows return zero probabilities and a selection sentinel of `-1`. Stop at the engine's terminal state before applying an action. Greedy ties use the lowest action ID. Sampling can use a caller-supplied generator on the logits' device.

The model scores cells independently of any explicit constraint search. Four residual blocks limit how far information travels through convolutions. A legal high score alone gives no guarantee of a completion. Phase 5 can use the verified target distribution over remaining solution cells as the supervision target for legal masked log probabilities. Full validation rollouts will still be needed to detect failures after an early placement.

### CPU and GPU measurements

The benchmark used real training inputs, four CPU threads, and five measurements after two warmups per case. Inference ran in inference mode. The diagnostic timings include a forward pass and backward on a mean of legal logits. Copies were timed separately with CUDA synchronization.

| Board at batch 32 | CPU forward / diagnostic | GPU forward / diagnostic | GPU inference allocated / reserved | GPU diagnostic allocated / reserved |
|---|---:|---:|---:|---:|
| 4×4 | 2.484 / 9.320 ms | 0.934 / 3.255 ms | 1.94 / 2.00 MiB | 3.71 / 4.00 MiB |
| 6×6 | 2.795 / 9.064 ms | 1.044 / 3.510 ms | 2.75 / 4.00 MiB | 8.25 / 28.00 MiB |
| 8×8 | 3.990 / 13.263 ms | 1.079 / 3.669 ms | 3.88 / 6.00 MiB | 12.88 / 32.00 MiB |

At 8×8 with batch 128, the diagnostic peaked at 44.52 MiB allocated and 64.00 MiB reserved. Those are PyTorch allocator measurements for the tested operations. Start Phase 5 at batch 32, then measure the full update step. For scale, two float32 optimizer state arrays per parameter would add roughly 2.30 MiB beyond weights and gradients. Saved activations, optimizer temporaries, allocator workspaces, and device context also affect actual training memory.

### Before-training validation

Each initialization seed scored the same 600 validation states and ran one deterministic episode per validation puzzle, across 50 distinct puzzles. The target mask was read for scoring after greedy selection.

| Seed | Overall actions | Mixed choices | Empty boards | No singleton move | No forced move | Complete solves |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 53.33% | 38.19% | 12.00% | 65.81% | 21.74% | 2.00% |
| 43 | 58.33% | 44.81% | 18.00% | 72.65% | 21.74% | 2.00% |
| 44 | 62.67% | 50.55% | 14.00% | 78.21% | 34.78% | 0.00% |

The mean and sample SD over initializations were 58.11% and 4.67 percentage points for overall actions, and 1.33% and 1.15 points for solves. A size-stratified bootstrap resampled whole puzzles with their states and seed outcomes intact. Its 95% intervals were 55.78–60.50% and 0.00–3.33%, respectively. The no-forced slice contains only 23 states. Model training is pending in Phase 5.
