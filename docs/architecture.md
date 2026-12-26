# Architecture

For the current screenshot-to-action pipeline, see the [browser architecture](extension-architecture.md) and [packaged offline demo](phase10g.md). The sections below follow implementation order. Earlier design proposals and deployment boundaries reflect their original experiments.

The repository uses a `src` layout so package imports resolve from the installed project rather than accidentally depending on the repository root.

- `environment`: validated region layouts, queen state, placement rules, action encoding, and ASCII rendering.
- `solvers`: expert search, bounded counting, and action replay.
- `generation`: seeded planting, connected region growth, uniqueness checks, and canonical layout identity.
- `api` serves local human play and read-only solver recordings. The React client lives in `web/`.
- `data`: observable feature encoding, verified policy targets, sampling, dataset integrity, and PyTorch loading.
- `models`: PuzzlePilot-Net V1 and legal action masking.
- `training`: supervised, fine-tuning, curriculum, and reinforcement-learning workflows (future phases).
- `evaluation`: observable placement baselines, rollout metrics, and dataset quality.
- `rl` contains fixed-size Gymnasium environments, development puzzle sources, and sparse rewards.
- `automation` confines browser interaction to the local puzzle environment.
- `vision` infers Play geometry, region partitions and visible symbols from one image with NumPy and optional CPU OpenCV.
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

The fully convolutional PyTorch policy consumes these spatial planes and scores one action per cell. Size-specific batches can preserve the unpadded representation. The reinforcement learning environment reuses the observable encoder and legal mask. Training on solution-consistent states alone does not teach recovery from incorrect moves. State counts and distributions also depend on the chosen puzzles and sampling method.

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

The mean and sample SD over initializations were 58.11% and 4.67 percentage points for overall actions, and 1.33% and 1.15 points for solves. A size-stratified bootstrap resampled whole puzzles with their states and seed outcomes intact. Its 95% intervals were 55.78–60.50% and 0.00–3.33%, respectively. The no-forced slice contains only 23 states.

## Supervised learning primitives (Phase 5A)

Supervised learning compares the policy's predictions with the solver's labels. For a board with several correct actions, the soft target `y` distributes unit mass uniformly over the correct choices. Given raw scores `z`, masked log-softmax computes `log p_i = z_i − logsumexp(z_legal)` for each legal action. Cross-entropy is `−∑ y_i log p_i`. Zero target entries are removed from the multiplication, which keeps an illegal log-probability of negative infinity from producing a NaN. Illegal logits receive zero gradient. Each legal logit receives `p_i − y_i` before the mean-reduction factor of `1/B`.

Target entropy `H(y) = −∑ y_i log y_i` is the cross-entropy attained when predictions match targets. A uniform target over K correct actions has entropy `ln(K)`. The remaining discrepancy is `KL(y || p) = CE − H(y)`. The diagnostics keep this signed difference intact so small negative roundoff stays visible. Probability mass on correct actions and top-1 accuracy track whether the model chooses from the right set. Low KL also requires allocating that mass according to the soft target within the correct set.

Backpropagation applies the chain rule to compute parameter gradients. AdamW takes a gradient descent step using estimates of first and second gradient moments. Its decoupled weight decay shrinks convolution kernels independently from that gradient update. The factory groups all ten convolution kernels under decay and excludes the head bias and 18 GroupNorm affine tensors. Gradient clipping scales the combined gradient vector to at most the configured L2 norm of 1.0. The training step clears old gradients, rejects nonfinite loss and gradients before the optimizer runs, and reports prediction metrics from the forward pass used for the update.

Strict loss validation checks target support, normalization, finiteness, and nonterminal rows. Diagnostics on the verified shard data can skip the synchronous target checks. The update path still guards loss, raw logits, and gradient norm. The benchmark also skips descriptive metric reductions and the post-clipping norm. Evaluation uses inference mode and leaves weights and optimizer state intact. Metrics can be merged by sample count and reported on mixed choices, empty boards, and states without singleton or forced moves. Empty slices have undefined means.

A checkpoint saves model and optimizer state, configuration, global step, seed, dataset fingerprint, feature schema, and Python, NumPy and PyTorch RNG state. Loading uses `weights_only=True`. AdamW restores moment tensors to the parameter device and keeps its non-capturable scalar step counters on CPU. RNG restoration is opt-in because exact continuation can depend on the available CUDA devices. The caller owns data order and sampler progress. Writes are staged beside the target and published atomically via a no-clobber hard link on the same filesystem. Explicit replacement is limited to matching checkpoint metadata and uses atomic replacement. The temporary CUDA round trip matched predictions and optimizer state after three updates. The maximum parameter difference after the same next update was zero.

### Diagnostic learning

On the first real CUDA batch, cross-entropy went from 2.89509249 to 2.96432543, while top-1 correctness went from 62.50% to 81.25% and correct mass went from 57.76% to 75.49%. The gradient norm dropped from 12.254225 to 1.000000 after clipping. All 29 tensors changed, with an update L2 norm of 0.54865465. Step size and the distribution within the correct set affect cross-entropy even when greedy choices improve.

The fixed-batch run used seed 42 and 32 distinct mixed-choice 6×6 train states across depths 0–4. Target entropy stayed at 1.33989704. All diagnostic thresholds were first met at the reported step 25. The run finished all 500 updates in 25.613 measured update seconds with CE 1.34002173, KL 0.00012460, top-1 100%, and correct mass 99.9896%. Intermediate measurements and exact state IDs are saved in the Git-ignored experiment JSON. The result measures memorization on one batch. Generalization requires evaluation on puzzles outside the update data.

### Full training-step memory

The RTX A500 benchmark used real train batches, FP32, two warmups after the first update, and eight timed repeats. It includes host-to-device transfer, forward, masked loss, backward, clipping, and AdamW. Collation and reporting are outside the timing. CUDA peaks are PyTorch allocator measurements.

| Board | Batch | Steady median | Samples/s | Peak allocated / reserved |
|---|---:|---:|---:|---:|
| 4×4 | 32 | 45.729 ms | 700 | 6.28 / 8.00 MiB |
| 6×6 | 32 | 40.549 ms | 789 | 9.28 / 12.00 MiB |
| 8×8 | 32 | 45.416 ms | 705 | 13.59 / 16.00 MiB |
| 8×8 | 128 | 40.309 ms | 3,175 | 43.93 / 48.00 MiB |

Weights and gradients each used 1,207,556 bytes. AdamW held 2,415,228 tensor bytes in total, of which 2,415,112 bytes were on CUDA. The measured first step includes cold costs. Its allocation figures are printed separately from steady-state peaks. Start Phase 5B with batch 32 to match the established loader, preserve more updates per pass through the small pilot, and leave headroom as training and validation reporting are added. The isolated throughput comparison does not measure learning at other batch sizes.

## Full supervised experiment (Phase 5B)

The `supervised_v1_seed42` run starts from the V1 policy initialized with seed 42. It uses the immutable v0.1 pilot with 400 train puzzles and 50 validation puzzles. The experiment checks the pinned semantic fingerprint and compares SHA-256 checksums for the requested split's shards and common metadata before loading. The test shards stay outside the experiment. All 20 pilot file hashes matched before and after the run.

| Setting | Value |
|---|---|
| Model and device | PuzzlePilot-Net V1, 301,889 parameters, CUDA FP32 on RTX A500 Laptop GPU |
| Seed and maximum epochs | 42, 50 |
| Loader | Batch 32, 0 workers, pinning off, final batches retained |
| AdamW | LR 0.001, weight decay 0.0001, betas (0.9, 0.999), epsilon 1e-8 |
| Gradient clipping | Global L2 norm capped at 1.0 |
| ReduceLROnPlateau | Minimum validation KL, factor 0.5, patience 3, absolute threshold 0.0001, minimum LR 0.00001 |
| Early stopping | Minimum validation KL, patience 10, strict improvement greater than 0.0001, minimum 10 completed epochs |

Each epoch visits all 4,800 training samples once in 150 same-size mini-batches. A mini-batch supplies one gradient and optimizer update. Training metrics use that update's pre-update predictions. Validation uses inference mode on all 600 states with fixed weights. Both paths aggregate detached sums by sample count. Validation also reports size, placement depth, mixed-choice, empty-board, no-singleton and no-forced-move groups. Empty metrics are stored as JSON null. Greedy rollouts batch active boards by size, encode observable engine state, and apply legal masked argmax from each empty board to termination.

Python, NumPy, PyTorch CPU and CUDA, and the sampler are seeded. The sampler derives order from the run seed and epoch. Deterministic PyTorch algorithms and cuDNN are enabled, cuDNN autotuning and TF32 are disabled, and cuBLAS uses a workspace configuration compatible with deterministic execution. Exact replay was verified on small CPU and CUDA fixtures in this environment. Cross-device or cross-version bitwise agreement is outside that verification. Run configuration, environment, exact command, Git revision and dirty paths are recorded with the artifacts.

Epoch 0 establishes the initial checkpoint, the early-stopping reference, and eligibility for both best checkpoints. ReduceLROnPlateau receives one sample-weighted validation KL per trained epoch and sets the following epoch's LR. With patience 3, a fourth consecutive bad scheduler epoch triggers a reduction. Early stopping tracks the observed minimum and the last meaningful improvement separately. Both best checkpoints consider the actual observed values. The best-solve checkpoint uses lower validation KL to break equal solve counts.

`last.pt` commits an epoch atomically after all validation work succeeds. It stores the optimizer, scheduler, early-stopping state, RNG, epoch, sampler epoch, update count, selection results and history alongside the model and data provenance. CSV, JSONL and summary views regenerate from that checkpoint on resume. If publication of a best checkpoint was interrupted after the epoch commit, the restored model can republish it. Nonfinite loss, logits or gradients abort training before an invalid optimizer update while preserving the preceding completed checkpoint. The resume fixture compared all model weights exactly, preserved LR and patience, and reproduced online and validation metrics with identical epoch ordering on CPU and CUDA.

### Measurements

The experiment stopped at epoch 12 with 1,800 updates after ten epochs without meaningful KL improvement from epoch 2. Training epochs took 17.45 seconds in total, approximately 3,301 states/s over 57,600 state visits. The training invocation after profiling took 21.23 seconds including validation, rollouts, checkpointing and logging. Peak PyTorch memory was 13.66 MiB allocated and 38 MiB reserved. LR was 0.001 for epochs 1–6, 0.0005 for epochs 7–10, and 0.00025 for epochs 11–12.

| Checkpoint | Epoch | Validation CE | Target entropy | Validation KL | Top-1 | Top-3 | Correct mass | Solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 0 | 2.841178 | 1.085259 | 1.755919 | 53.33% | 83.50% | 53.28% | 1/50 |
| Best KL and best solve | 2 | 1.359284 | 1.085259 | 0.274026 | 98.17% | 100% | 88.98% | 37/50 |
| Last | 12 | 1.705105 | 1.085259 | 0.619846 | 99.17% | 100% | 95.82% | 37/50 |

All four checkpoint files reproduced the logged validation metrics and rollout summaries after independent CUDA reloads. Epoch 2 solved 10, 7, 8, 7 and 5 puzzles of the ten per size from 4×4 through 8×8. The 74% overall solve rate was 5.28 percentage points above the earlier 68.72% forced-move-first reference, which aggregates randomized trials. Epoch 2 top-1 was 97.57% on mixed choices (453 states), 96.00% on empty boards (50), 97.01% without a singleton move (234) and 82.61% without a forced move (23).

Online training KL reached 0.000610 while validation KL rose after epoch 2. This supports overfitting to the soft-target distribution on the pilot even as validation top-1 improved. Correct mass and KL capture different properties of a distribution since KL also penalizes the model for underweighting individual valid actions. Generalization here is to new puzzles within the same generator and size range. The 50 validation puzzles, especially the ten per size, and the pilot's bias toward singleton regions constrain the comparison.

### CUDA profiling

On isolated models using batch 32, 12 measured repeats per path gave median immediate versus deferred reporting times of 9.47 versus 6.72 ms at 4×4 and 8.41 versus 7.45 ms at 8×8. The deferred path retains the pre-clipping norm and aggregates metrics on-device, avoiding the per-batch metric transfer and unused post-clipping norm. In separately synchronized 8×8 stage timings, backward took 3.32 ms, forward 1.52 ms, metrics 1.00 ms, and AdamW 0.81 ms. Loss took 0.36 ms, gradient norm 0.45 ms, and clipping 0.15 ms. The two essential finiteness reads took 0.21 and 0.13 ms after fencing the previous stage. Those fences affect timing and drain the queue ahead of each host read, so stage medians describe isolated costs. CUDA profiling preceded reseeding and fresh initialization for the recorded training run.

## Independent held-out evaluation (Phase 5C)

The primary checkpoint was fixed before evaluation at `experiments/supervised_v1_seed42/checkpoints/best_kl.pt`, epoch 2 and optimizer step 300. The protocol records its SHA-256, the model tensor fingerprint, the full V1 configuration, the v0.1 semantic fingerprint, the Git revision and working-tree status, and seed 42. It also pins greedy complete-puzzle solve rate and the matched forced-move-first comparison as primary outcomes. The seed-42 initialization is a predeclared learning reference. The same scoring pipeline reproduced 600 validation state scores and 37 of 50 validation solves before test inference began.

The recorder feeds the model observable feature tensors in evaluation and inference modes. Offline state predictions use same-size batches of 32 and are saved by state ID. Puzzle rollouts start on empty boards and take the highest-logit legal action, with row-major tie-breaking, through solution or dead end. Each neural policy has one rollout per puzzle. The recorder saves logits, legal actions, placements, probabilities and timing. Scoring joins labels by state ID later, and failure analysis joins the previously verified orientation-specific reference solution by puzzle fingerprint. Saved predictions can be analyzed again after an interrupted export with `scripts/evaluate_held_out.py --analyze-only`. The report generator reads completed artifacts directly.

The baselines reuse the existing Phase 3C action rules on the same 50 puzzles. First legal runs once per puzzle. Uniform legal and the two heuristics with randomized fallbacks run 100 seeded trials per puzzle. Action correctness uses the exact conditional expectation for the baseline’s action support on each labeled state. Rollout aggregation takes each puzzle’s trial mean first. In particular, 5,000 forced-move-first trials still provide 50 paired puzzle outcomes. Finite trials introduce Monte Carlo error in those per-puzzle means. The bootstrap treats these estimates as fixed, so it captures puzzle sampling variability without a separate within-puzzle Monte Carlo term.

The bootstrap uses 10,000 seed-42 resamples of whole puzzles within board size. The same draw carries all relevant states, rollout outcomes, and baseline comparisons. Grouped action metrics preserve sample weights and include interval estimates when at least five distinct puzzles contribute. Solve rates and paired solve differences give puzzles equal weight. The overall neural solve result also has a Wilson interval. Each subgroup reports its sample count, and empty groups have null means.

| Measure | Epoch-2 validation | Independent test |
|---|---:|---:|
| Sampled states | 600 | 600 |
| Top-1 accuracy | 98.17% | 98.50% |
| Top-3 accuracy | 100% | 100% |
| Cross-entropy | 1.359284 | 1.387624 |
| KL divergence | 0.274026 | 0.302365 |
| Correct probability mass | 88.98% | 88.37% |
| Greedy solves | 37/50 | 36/50 |

The frozen policy’s test solve rate was 72.00% with a 95% Wilson interval of 58.33–82.53% and a stratified-bootstrap interval of 60.00–84.00%. The accuracy interval was 97.33–99.50%, and the correct-mass interval was 87.22–89.44%. Forced-move-first solved 70.46% of puzzle-weighted trials. The paired difference was +1.54 points (95% interval −12.06 to +15.02), with 16 puzzles favoring the model, 14 favoring the baseline, and 20 ties. The interval includes zero. The model solved 10, 7, 8, 6, and 5 of ten puzzles per size from 4×4 through 8×8. The matched forced-move-first rates for those sizes were 39.10%, 53.90%, 88.60%, 77.30%, and 93.40%. Ten puzzles per size and the pilot’s generator-dependent singleton prevalence limit size comparisons.

The failure classifier locates the first legal placement outside the unique solution. An error makes the remaining placement-only episode unsolvable, so later moves stay in the replay but leave the solution-preserving accuracy denominator. The 14 first errors occurred at depths 1, 2, 3, 4, and 5 on 2, 2, 6, 3, and 1 puzzles, respectively. The second-ranked move was correct in ten failures and the third-ranked move was correct in four. Twelve errors ignored an available forced move, six ignored an available singleton, two occurred without a forced move, and three were within 0.1 logits of the highest-ranked correct action. Flags can overlap. All 50 first placements were correct. The autonomous trajectory scored 94.62% over 260 decisions through each first error, compared with 98.50% on sampled solution-consistent states. Forced moves were available on 92.31% and 97.00% of the two state sets, respectively.

On the RTX A500 Laptop GPU, the warmed, single-board forward pass took 1.17 ms median and 1.62 ms P95 over 285 decisions. Timing fences CUDA on both sides of the forward call. Mean end-to-end episode time was 12.69 ms including state encoding, transfers, masking, placements, and trace collection. There were zero invalid actions. Parameter fingerprints, all 20 pilot file hashes, and the original training run’s file hashes matched before and after evaluation. The v0.1 test labels are now used. Preserve this run for review, use development splits to investigate errors, and reserve a new untouched benchmark before the next final evaluation.

## Fine-tuning data preparation (Phase 6A)

The dedicated configuration `configs/datasets/phase6a_v1_0.json` uses explicit quotas for each board size and split. The earlier `training_v1_0.json` remains a provisional request. Before generating, the benchmark hashes v0.1 and the completed Phase 5A–5C artifacts, checks the epoch-2 checkpoint identity, and extracts all 500 v0.1 canonical fingerprints. Those identities serve as exclusions. Phase 5C test outcomes and traces supply no inputs to the dataset.

The standard and legacy delayed generators retain their original seeded behavior. Fractional delays protect `floor(size × fraction)` planted cells before releasing their frontiers. Balanced growth picks a random available edge from the smallest region with remaining frontier. Mutation tries a bounded sequence of boundary transfers from larger to smaller neighboring regions. Every transfer keeps the queen anchors, verifies the donor remains connected, and reduces region-size imbalance. The receiver remains connected through the transfer edge. A complete candidate must still pass the original board rules and the expert solver’s uniqueness count.

The benchmark compares a matched candidate budget at 5×5 through 8×8 with three seeds. Its candidate-layout statistics include duplicates and later solver rejections. Its accepted-layout statistics summarize distinct unique puzzles. The build freezes mode weights from those measurements before starting reserved generation. It uses development seed 610421 and reserved seed 862147. Each size, split, and mode has an independent derived candidate stream, an exact target apportioned by largest remainder, and finite attempt and time budgets. A single exclusion set per size spans all its mode/split groups. Pool checkpoints written per size allow a repeat invocation to skip completed sizes. A shortfall remains visible as a partial status and blocks the training loader.

Each new training puzzle receives 12 stratified states and a corrected rollout from the frozen Phase 5B epoch-2 policy. CUDA inference is in evaluation and inference modes, using observable tensors and legal-action masking. Beginning at the empty state, the model proposes a greedy placement. The verified target identifies the remaining correct queens. If the proposal is wrong, the lowest row-major correct action is applied and the intervention is recorded. The model continues on that valid trajectory. This is Dataset Aggregation–inspired expert-corrected collection with one frozen policy. Unrestricted on-policy collection could visit states that require action removal. Those states have no valid placement-only target in this task.

The builder deduplicates by canonical puzzle, oriented layout, and sorted placed actions. Training JSONL sidecars record both sources when they share a state, plus the proposal, probability, correction, resulting action and target set. The compressed numeric arrays retain the original ten observable feature channels, masks, and target distribution. Model inputs contain the observable tensor. Policy and expert bookkeeping remain in the sidecar or supervision fields. Schema 2 includes provenance in the semantic digest and has file-level SHA-256 checksums.

Validation and reserved test use the same 12-state depth-stratified sampler. Their pools are generated and verified independently of model outputs. Only structural and expert integrity checks run on the reserved split. Deep verification checks solver uniqueness, every feature and target, exact references, complete depth coverage, seeded training provenance, and corrected trajectory transitions. It uses the existing verification and loader entry points and keeps the previous artifact format readable.

Challenge filters are deterministic. They cover singleton counts on the full board, singleton and forced availability at the state, mixed legal choices, depths from 2 through size minus 2, and sizes 7–8. The high-search-cost filter uses nodes visited at or above the training-puzzle 90th percentile with the higher quantile method. These are measurable evaluation slices. Solver effort and lack of forced moves do not by themselves establish difficulty for people or learned policies.

### Measured benchmark and frozen mixture

Each benchmark cell used 384 attempts across seeds 60017, 60029, and 60041. Candidate and accepted singleton distributions, duplicate rates, throughput, and solver counters are recorded in `experiments/phase6a/generation_benchmark.json`.

| Size | Standard | Legacy delay | Delay 20% | Delay 30% | Delay 40% | Delay 50% | Balanced | Mutation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5×5 | 81 | 300 | 211 | 211 | 300 | 300 | 1 | 113 |
| 6×6 | 11 | 236 | 47 | 47 | 119 | 236 | 0 | 81 |
| 7×7 | 2 | 104 | 5 | 37 | 37 | 104 | 0 | 27 |
| 8×8 | 0 | 91 | 0 | 9 | 30 | 91 | 0 | 26 |

Legacy delay gave the best yield at the larger sizes. At 8×8, accepted legacy-delay puzzles averaged 4.09 singleton regions. Delay 40% averaged 3.17, and mutation averaged 2.46. The mixture retains useful legacy-delay yield while allocating most of the larger-board budget to lower-singleton options. Balanced growth yielded one unique board across the four sizes, which supplied too little accepted data to characterize its puzzle distribution.

| Size | Frozen mode weights | Training puzzles / states | Validation puzzles / states | Reserved puzzles / states |
|---|---|---:|---:|---:|
| 4×4 | Standard 100% | 200 / 2,525 | 40 / 480 | 40 / 480 |
| 5×5 | Standard 40%, mutation 40%, delay 20% at weight 20% | 400 / 5,749 | 60 / 720 | 60 / 720 |
| 6×6 | Mutation 45%, delay 20% at weight 30%, delay 40% at weight 25% | 800 / 12,659 | 100 / 1,200 | 100 / 1,200 |
| 7×7 | Mutation 35%, delay 30% at weight 50%, legacy delay 15% | 1,200 / 20,704 | 150 / 1,800 | 150 / 1,800 |
| 8×8 | Mutation 40%, delay 40% at weight 45%, legacy delay 15% | 1,400 / 25,819 | 150 / 1,800 | 150 / 1,800 |
| **Total** | | **4,000 / 67,456** | **500 / 6,000** | **500 / 6,000** |

All 5,000 puzzles met their quotas. Generation took 503.88 seconds with four CPU workers. The sampling and write phase took 132.95 seconds, with frozen-model inference on the RTX A500 Laptop GPU. Staged deep verification took 55.33 seconds. The published dataset occupies 42,176,452 bytes, of which 9,320,675 bytes are compressed numerical shards. The v1.0 semantic fingerprint is `616c0ec822a6d01991d9ea4c88882c83dca7bd7dc0a3c5bed431814aac9a7b57`. All 51 original artifact files and the frozen model tensor fingerprint matched the recorded values.

The 48,000 stratified training states and 27,200 corrected-policy states shared 7,744 state IDs. Their union contains 67,456 rows and keeps all 4,983 distinct intervention states. The overall intervention rate was 18.32%, rising to 29.25% at depth 3. During interventions, 24.12% of states had an available singleton move and 77.92% had a forced move. These figures measure the frozen policy along corrected trajectories.

### Development quality and validation subsets

| Development metric | v0.1 train and validation | v1.0 train and validation |
|---|---:|---:|
| Puzzles | 450 | 4,500 |
| States | 5,400 | 73,456 |
| Mean singleton regions | 2.26 | 2.15 |
| Zero singleton regions | 22.00% | 8.00% |
| At most one singleton region | 38.00% | 28.18% |
| More than half singleton regions | 5.56% | 1.47% |
| States without an available forced move | 177 | 2,660 |

Mean singleton counts for sizes 6, 7 and 8 fell from 3.04, 3.14 and 4.08 to 1.63, 2.24 and 3.02, respectively. The v1.0 development distribution includes a much larger share of 7×7 and 8×8 puzzles and a higher singleton mean at size 5. Aggregate zero-singleton prevalence fell even as it rose within each of sizes 6–8. Forced moves remain available in 96.38% of the new development states. The report exposes these distributions, benchmark yields and training replays for scrutiny.

| Validation subset | Puzzles | States |
|---|---:|---:|
| Zero-singleton board | 52 | 624 |
| At most one singleton region | 150 | 1,800 |
| No available singleton move | 464 | 1,780 |
| No available forced move | 97 | 148 |
| Mixed-choice state | 500 | 4,747 |
| Intermediate depth | 500 | 3,520 |
| Size 7 or 8 | 300 | 3,600 |
| At least 55 search nodes | 47 | 564 |

The reserved split contains 500 independently seeded puzzles. Its structural and expert checks are complete. Predictive evaluation remains reserved for a later phase.

## Controlled full-network fine-tuning (Phase 6B)

The protocol pins the v0.1 epoch-2 V1 checkpoint at step 300 and the verified v1.0 dataset. Each arm creates an independent 301,889-parameter instance and copies the original tensor values. AdamW starts with empty state and all network parameters are trainable. Transfer learning starts from the learned weights. Starting the optimizer afresh makes the two arms use comparable moment estimates from their own training streams.

V2-A samples rows with stratified provenance, including rows shared with expert-corrected collection. V2-B samples the full deduplicated training inventory. Both train with the original masked soft-target loss, FP32, batch 32, seed 42, AdamW LR 0.0001, weight decay 0.0001, and gradient clipping at L2 norm 1.0. There is no scheduler or performance-based stopping. Sample presentations and board-size counts are matched. The number of eligible unique states and visits to intervention states can differ.

The common board-size schedule has 225, 450, 900, 1,350, and 1,575 updates at sizes 4–8. It is shuffled once from a dedicated seed stream. Seeded per-arm, per-size permutations consume one cycle without replacement. At a cycle boundary the batch keeps the previous tail, and colliding new-cycle indices are deferred within the new permutation. The serialized cursor and plan fingerprint recover the exact batch stream. The optimizer, global step, history, sampling position, and RNG states are saved atomically in `last.pt`. This commits each 500-update window after validation.

The frozen V1 baseline and four observable heuristics run on the same 500 v1.0 validation puzzles. Each randomized heuristic uses 20 seeded episodes per puzzle with equal puzzle weighting. Neural validation uses all 6,000 sampled states and one greedy episode per puzzle at step 0 and every 500 updates. The engine supplies legal moves, and only the observation is passed to the model. A reference solution is joined afterward to locate the first non-solution placement. Board-level challenge groups report solves, and state-level groups report action accuracy and target-support probability mass.

The primary comparison pairs the final 4,500-update checkpoints by canonical validation puzzle. A separate best-solve checkpoint uses lower KL to break solve ties, and a best-KL checkpoint uses the observed minimum KL. The comparison reloads all checkpoint roles, verifies recorded outcomes, and forms 10,000 size-stratified paired puzzle bootstrap resamples. The interval describes variation across validation puzzles from one training seed. It does not measure variability across training runs. The legacy check uses the 50 v0.1 validation puzzles and 600 states to detect changes after adaptation. Selection uses v1.0 validation only.

Parameter adaptation is summarized as the L2 norm of each group before and after training and the L2 norm of the difference relative to its initial norm. The groups are the input stem, the four residual blocks, and the policy head. The final AdamW counters verify that all parameter tensors participated throughout training. Relative norm changes quantify how far the weights moved and do not establish feature importance.

### Measured comparison

The matched shared board-size schedule SHA-256 is `080687bf48632c4e9605e39513ecad6c73ae61d34cc1cd39304dcdc3e689eb17`. Each arm completed 4,500 optimizer updates and 144,000 presentations across all 4,000 training puzzles. V2-A covered 48,000 unique rows and repeated 96,000 presentations. V2-B covered 67,456 unique rows and repeated 76,544 presentations. V2-A presented 813 distinct intervention states a total of 2,439 times. V2-B presented 4,983 distinct intervention states a total of 10,432 times. These counts reflect the natural cycling sampler.

| Model on v1.0 validation | Update | Solved | Top-1 | Top-3 | KL | Correct mass |
|---|---:|---:|---:|---:|---:|---:|
| Frozen V1 | 0 | 201/500 | 95.80% | 99.53% | 0.496734 | 82.36% |
| V2-A final, best solve and best KL | 4,500 | 350/500 | 98.37% | 99.95% | 0.202394 | 91.32% |
| V2-B final and best KL | 4,500 | 352/500 | 97.90% | 99.92% | 0.198825 | 90.88% |
| V2-B best solve | 4,000 | 355/500 | 97.70% | 99.87% | 0.205284 | 90.25% |

The primary final-budget difference was +0.40 points for V2-B, with a 95% interval of −3.40 to +4.20 points and 49 wins, 47 losses, and 404 ties. V2-A improved over frozen V1 by +29.80 points (95% interval +24.60 to +35.00), and V2-B by +30.20 points (+25.20 to +35.40). The matched comparison on 7×7 and 8×8 puzzles gave V2-B +1.33 points (−4.33 to +7.00). The secondary best-solve comparison gave V2-B +1.00 point (−2.80 to +4.80). The incremental solve-rate benefit of combined data remains uncertain.

| Size | Frozen V1 solves | V2-A final | V2-B final |
|---|---:|---:|---:|
| 4×4 | 34/40 | 39/40 | 37/40 |
| 5×5 | 26/60 | 52/60 | 55/60 |
| 6×6 | 44/100 | 78/100 | 75/100 |
| 7×7 | 53/150 | 94/150 | 100/150 |
| 8×8 | 44/150 | 87/150 | 85/150 |

On 148 no-forced-move states, action accuracy was 66.22%, 87.84%, and 83.78% for V1, A, and B. Their no-singleton action accuracies were 91.74%, 97.81%, and 97.58% across 1,780 states. On the 47 high-search-cost puzzles they solved 14, 14, and 19, respectively. The report preserves denominators, support mass, and puzzle paths for the other groups. Forced-move-first solved 59.76% of its v1.0 validation trials.

Legacy v0.1 validation solves were 37/50 for V1, 42/50 for A, and 41/50 for B. Both fine-tuned models improved aggregate action accuracy and correct mass on that split. The B model's 8×8 top-1 accuracy went from 98.33% to 95.83%. These results show no aggregate catastrophic forgetting on this regression set, with a size-specific regression worth tracking.

| Parameter group | V2-A relative change | V2-B relative change |
|---|---:|---:|
| Input stem | 8.51% | 8.72% |
| Residual block 1 | 17.48% | 17.83% |
| Residual block 2 | 19.29% | 19.19% |
| Residual block 3 | 20.52% | 20.70% |
| Residual block 4 | 20.77% | 20.28% |
| Policy head | 22.81% | 20.55% |

Update windows took 126.38 seconds for A and 150.20 seconds for B. Their periodic validation and rollout passes took 48.19 and 55.00 seconds, respectively, excluding the shared initial baseline. Both peaked at 13.83 MiB allocated and 18 MiB reserved in PyTorch's CUDA allocator during training. Independent reloads reproduced all four roles for each arm, and all 90 original artifact file hashes matched. The offline dashboard and its side-by-side replays use only recorded validation decisions.

## Multi-seed objective and initialization ablations (Phase 6C)

The Phase 6C protocol defines five conditions across seeds 42, 43, and 44. A uses stratified data and the existing soft-target cross-entropy. B changes the data to the combined deduplicated pool. C uses the combined pool with set NLL. D uses that pool with an equal mixture of soft-target cross-entropy and set NLL. A through D copy the same pretrained V1 weights. E uses the combined pool and cross-entropy with a fresh V1 initialization for its training seed. No condition changes the architecture or target distributions.

The update budget is 4,500 per run, with the Phase 6B batch size, FP32 precision, optimizer settings and fixed board-size quotas. The schedule is independent of model initialization. Within each seed, B, C, D and E use the same eligible states and the same sample-index order. Phase 6B runs can be reused when the dataset identities, training controls, sample plan, and checkpoint roles agree. Extra metrics that were unrecorded during those historical runs remain unavailable at intermediate updates. Their endpoints are remeasured.

For legal action set L, correct set C, and logits z, set NLL is `logsumexp(z[L]) - logsumexp(z[C])`. A common shift by the maximum legal logit preserves accuracy at large offsets. Illegal actions are masked and receive zero gradient. If all legal actions are correct, the terms cancel and give zero. With a single correct action it reduces to the ordinary masked single-label cross-entropy. Uniform-target cross-entropy additionally penalizes low probability on each correct alternative. Hybrid training combines the two objectives with coefficient 0.5. Windows record their optimized objective separately from cross-entropy, KL, and set NLL.

Validation continues at update 0 and every 500 updates. It measures the original target metrics, set NLL, and the distribution conditional on the correct set. The latter includes the largest conditional probability and entropy on states that have multiple correct moves. This helps distinguish strong total mass on the correct set from concentration on one of its actions. When a greedy rollout fails, the analysis joins the hidden answer after selection and records the ranks of remaining correct moves at the first error. No labels enter the autonomous policy call.

Final solve rate is the primary metric. The predefined differences are B minus A for additional policy states, C minus B for set loss, D minus B for hybrid loss, and B minus E for initialization. The initialization comparison applies to the shared learning rate and update budget. The paired bootstrap draws 10,000 samples of canonical puzzles within board size. Each draw moves all matched seed outcomes for its selected puzzles together. Seed-specific differences and sample standard deviations describe observed training variability separately. Three seeds give limited precision for the latter.

The selected Phase 6D condition maximizes mean final solve rate across the three seeds, with mean KL as the secondary criterion. The condition's seed-42 final checkpoint is the predeclared representative. Legacy v0.1 validation is a secondary regression check. Both test splits are outside model selection and predictive evaluation.

The matrix completed with 13 new CUDA runs and reuse of `experiments/phase6b/v2_a_seed42` and `experiments/phase6b/v2_b_seed42`. Every row below represents 500 validation puzzles per seed. Frozen V1 solved 201/500 (40.20%) and reached 95.80% top-1 accuracy on 6,000 validation states.

| Condition | Seed 42 solves | Seed 43 solves | Seed 44 solves | Mean solve rate | Sample SD (pp) | Top-1 | Correct mass | KL | Set NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 350 | 353 | 338 | 69.40% | 1.59 | 97.83% | 90.86% | 0.197055 | 0.110145 |
| B | 352 | 351 | 350 | 70.20% | 0.20 | 97.86% | 90.80% | 0.198996 | 0.111095 |
| C | 312 | 312 | 316 | 62.67% | 0.46 | 98.91% | 98.72% | 5.961040 | 0.029446 |
| D | 360 | 360 | 368 | 72.53% | 0.92 | 98.60% | 92.80% | 0.229675 | 0.085467 |
| E | 311 | 317 | 317 | 63.00% | 0.69 | 97.34% | 87.03% | 0.270163 | 0.157974 |

| Matched comparison | Final solve difference (pp) | 95% puzzle-bootstrap interval (pp) |
|---|---:|---:|
| B minus A, combined data | +0.80 | −1.47 to +3.07 |
| C minus B, set NLL | −7.53 | −11.07 to −4.13 |
| D minus B, hybrid loss | +2.33 | +0.47 to +4.27 |
| B minus E, pretrained initialization | +7.20 | +4.20 to +10.20 |

On 7×7 and 8×8 puzzles, mean solve rates for A through E were 59.11%, 60.33%, 53.67%, 62.56%, and 53.44%. For the 148 no-forced-move states, their top-1 accuracies were 86.71%, 85.59%, 81.31%, 86.49%, and 81.98%. C reached 98.72% total correct mass and concentrated 90.01% of that mass on its top correct move when there was a choice of correct actions. The corresponding conditional peak was 35.98% for B and 39.11% for D. D first reached 70% solves at updates 3,000, 4,000, and 3,000. B first reached that mark at 4,000 for all three seeds.

Mean legacy v0.1 validation solve rates for A through E were 86.67%, 86.67%, 82.67%, 89.33%, and 78.67%. Frozen V1 solved 74.00%. Mean legacy top-1 accuracy improved in every condition overall. In the 8×8 slice, A and B had 97.50% and 98.06% top-1 accuracy, compared with 98.33% for frozen V1.

The 13 new runs took 815.71 seconds in optimizer windows. Peak training allocation was 14.09 MiB, with 18.00 MiB reserved by PyTorch's CUDA allocator. All 141 original artifact hashes matched after analysis.

The selected checkpoint is `experiments/phase6c/v2_d_seed42/checkpoints/last.pt` at update 4,500. It solved 360/500 validation puzzles. `experiments/phase6c/candidate.json` records its checkpoint and tensor hashes. The offline `experiments/phase6c/research_comparison.html` includes the learning curves, challenge slices, first-error depth and ranks, and per-run resource measurements.

## Independent final supervised evaluation (Phase 6D)

The evaluation locks V2-D seed 42 at the end of its fixed budget. Neural comparisons use frozen V1 epoch 2 and V2-B seed 42 at update 4,500. Forced-move-first, singleton-first and uniform random legal use 100 independent seeded trials per puzzle. The forced and singleton rules choose the first preferred action in row-major order when available and randomly choose a legal action otherwise.

The capture gate verifies exact checkpoint and tensor hashes, the dataset manifest, and reproduced validation counts and action metrics. It reconstructs validation features and masks with the engine and replays a representative decision path twice per size and model. Each held-out state forward consumes only the feature tensor. Rollouts start with no queens and use only encoded boards, legal masking, and greedy action selection. The resulting traces are paired by canonical puzzle fingerprint. References are joined afterward to locate each first incorrect placement.

Action metrics weight every state equally. For randomized policies, rollout rates first average all trials within each puzzle. The dataset-weighted solve rate then weights each puzzle equally. The macro solve rate weights each board size equally, reducing the influence of the larger 7×7 and 8×8 strata. The predefined primary comparison uses 10,000 deterministic whole-puzzle bootstrap draws stratified by board size. The V1 and V2-B comparisons and challenge slices provide secondary evidence.

The multiclass Brier score is the sum of squared errors against the original uniform probability distribution on correct actions, averaged across states. A top-ranked move can be correct while receiving less than unit probability because other choices are also correct. The reliability table shows selected-action probability and observed correctness alongside a uniform-correct reference. Rollout confidence comparisons are descriptive and can compare states at unequal depths.

The portable artifact contains CPU-resident FP32 tensors, architecture configuration, feature schema, model card, and file hashes. Its loader checks the manifest and uses PyTorch's tensor-only deserialization. Benchmarks separate device-resident forward time from feature encoding, transfer and masking. They use validation boards, 10 warmups and 40 timed repetitions for each device, size and batch size.

V2-D solved 348 of 500 test puzzles (69.60%, Wilson 95% CI 65.43% to 73.47%) and reached 98.60% top-1 on 6,000 states. Validation measured 72.00% solves and 98.50% top-1. Correct mass went from 92.75% to 92.58%, and KL from 0.224508 to 0.234839. The largest size-specific solve decrease was 14.00 points at size 6. Size 8 improved by 6.00 points.

| Policy | Dataset-weighted solve | Macro solve | Test top-1 |
|---|---:|---:|---:|
| Frozen V1 | 41.00% | 49.40% | 95.52% |
| V2-B | 71.60% | 77.27% | 98.18% |
| V2-D | 69.60% | 75.33% | 98.60% |
| Forced-move-first | 56.80% | 54.37% | 98.38% |
| Singleton-first | 9.46% | 10.99% | 90.57% |
| Uniform random legal | 1.18% | 2.32% | 49.41% |

The paired V2-D advantage over forced-move-first was 12.80 percentage points (95% puzzle-bootstrap interval 8.25 to 17.36). V2-D led frozen V1 by 28.60 points (23.60 to 33.60). The V2-D minus V2-B difference was −2.00 points (−5.00 to +1.00), with uncertainty in the direction of the difference. V2-D remains the checkpoint fixed before test.

Among 152 V2-D failures, the highest-ranked correct move was second in 118 and among the top three in 132. The policy ignored an available forced move in 107 failures and an available singleton move in 46. The most frequent first-error depth was two queens placed (41 failures). The soft-target Brier score was 0.035307. Mean selected-action probability on the labeled states was 43.80% and empirical correctness was 98.60%. These quantities measure different properties of a policy with multiple correct actions.

The portable model stores 1,207,556 bytes of FP32 parameters in a 1,215,238-byte archive. The original training checkpoint is 3,744,659 bytes. CPU and CUDA reloads each reproduced exact logits on 24 validation boards and matched masked probabilities and greedy actions. For an 8×8 board, median batch-one forward times were 0.972 ms on CPU and 2.314 ms on CUDA. At batch 128 the respective forward throughputs were 3,824 and 24,070 boards per second. These measurements describe this machine and timing setup.

### Independent RL benchmark design

Phase 6D consumed the v1.0 test benchmark. The `v1.1_rl_benchmark` configuration fixes independent generation, rollout and bootstrap seeds, the 40/60/100/150/150 size quotas, and the same per-size generation mixture. At generation time, build the exclusion set from the canonical fingerprints of every split of both earlier datasets and of future RL development boards. Verify uniqueness, record the exclusion-set hash and generator provenance, and publish the resulting manifest before opening any benchmark predictions. Compare a frozen RL policy to the exported V2-D policy using the same test puzzles and placement-only interface. Choose hyperparameters on development data and protect both used supervised benchmarks from future training and checkpoint selection.

## Reinforcement learning environment (Phase 7A)

Reinforcement learning uses feedback from actions taken in an environment. The Markov decision process defines the reset state distribution, state, actions, transitions, and reward. Here the state includes the region layout, placements, and episode bookkeeping. The policy observes the ten planes from feature schema 1. The planes contain the geometry and placements needed to derive legal actions. A finite limit adds a step counter to the episode bookkeeping, exposed as `episode_step` in `info`.

```mermaid
flowchart LR
    R["Seeded reset selects an empty board"] --> O["Encode observation and legal mask"]
    O --> A["Agent selects a row-major action"]
    A --> E["PuzzleBoard applies placement rules"]
    E --> F["Return observation, reward, and end flags"]
    F -->|Episode continues| A
    F -->|Terminated or truncated| R
```

Each `PuzzlePilotEnv` fixes `N` at construction. Its action space is `Discrete(N*N)` and its observation space is `Box(0, 1, (10, N, N), float32)`. Action `row * N + column` attempts one placement. A valid transition adds exactly one queen. The board engine determines placement legality, `SOLVED`, and `DEAD_END` using observable rules. A legal move can make completion impossible while additional legal placements remain. Play continues until the engine detects a natural outcome or the optional step limit is reached.

| Outcome | Default reward | Terminated | Truncated |
|---|---:|---|---|
| Legal placement, episode continues | 0 | False | False |
| Solved | +1 | True | False |
| Engine dead end | −1 | True | False |
| In-space illegal placement | −1 | True | False |
| External limit on a continuing board | 0 | False | True |

Episode return is the sum of immediate rewards with gamma = 1.0. Start with this discount in Phase 7B because at most `N` legal placements precede the terminal reward. The environment returns immediate rewards. The learner applies discounting or value bootstrapping. `RewardConfig` holds the terminal values. Terminal success, dead ends and illegal placements take precedence over the external limit. Malformed or out-of-range IDs raise `ValueError` before the episode advances. `step` before reset or after an episode ends raises `RuntimeError`.

`reset(seed=None, options=None)` returns `(observation, info)` and `step(action)` returns `(observation, reward, terminated, truncated, info)`. The info fields are `board_size`, `queen_count`, `episode_step`, `legal_action_count`, `action_mask`, `board_status`, `end_reason`, `last_action_legal`, and `solved`. The Boolean length-`N*N` masks from `info` and `action_masks()` both describe the board, and they match observation channel 1 in row-major order. Natural terminal boards have all-false masks. Illegal termination preserves the board and its legal mask. A live board truncated by the step limit preserves its final observation and legal mask for value bootstrapping. The agent uses the episode flags to stop stepping in both cases. All returned arrays are independent of the stored board.

`PuzzleSource` caches validated empty layout templates by size. The dataset source verifies the v1.0 inventory and projects its canonical JSONL onto the requested development split and geometry fields. It decodes only eligible region matrices and does not deserialize audit labels or read state shards. Each reset copies the selected empty template. Explicit indices select a known eligible layout without consuming a random puzzle draw. A seeded reset initializes Gymnasium's local NumPy generator, and subsequent unseeded resets advance it. The action space has a separate seed for reproducible agents. ANSI rendering returns board text on request, and `close()` can be called repeatedly.

The official Gymnasium 1.4.0 checker passed for all five sizes. Frozen V2-D matched every archived action, board state, mask, and terminal outcome across 500 validation layouts, solving 360 puzzles. The 500 training-layout random episodes completed with zero illegal placements.

The CPU benchmark used 30 warmup and 500 measured episodes per size and timed 2,500 standalone encodings per size. Operation latencies are medians. Throughput measures the complete environment loop with reset, mask retrieval and uniform action sampling. The first construction took 870.78 ms to verify and cache the training inventory. Later constructions used the cache and took 0.56 to 1.02 ms.

| Size | Reset (µs) | Encoding (µs) | Mask (µs) | Step (µs) | Transitions/s | Episodes/s |
|---|---:|---:|---:|---:|---:|---:|
| 4×4 | 722.30 | 423.75 | 209.65 | 948.60 | 661 | 230 |
| 5×5 | 315.40 | 179.70 | 91.00 | 408.20 | 1,227 | 349 |
| 6×6 | 298.25 | 180.90 | 86.60 | 384.50 | 1,313 | 322 |
| 7×7 | 412.35 | 353.20 | 112.20 | 525.00 | 974 | 209 |
| 8×8 | 309.10 | 267.00 | 89.50 | 398.70 | 1,249 | 240 |

The encoder uses preloaded empty training boards for its standalone timing. End-to-end measurements cover natural episodes. Timing variation on this machine limits size-to-size comparisons. The saved benchmark includes P95 latencies and step-only throughput.

### Rollout design requirements

Group vector environments by size to keep tensor and action-mask shapes homogeneous. Apply masks at selection and log-probability computation. Stop the return at an environment termination and bootstrap value from the final observation when an external limit truncates a live board. Keep development model selection on validation and reserve the future RL benchmark for an independent comparison.

## Reinforcement learning rollouts (Phase 7B)

On-policy experience records actions sampled under a known behavior policy and the log probabilities that policy assigned to them. A synchronous batch keeps independent boards and reset RNG streams in one process. Each call to `step` advances every selected live slot exactly once. Its output owns the post-step observation, legal mask, reward and episode flags. The collector copies the transition before resetting completed slots. Live slots continue across horizons, and monotonically increasing per-slot counters yield unique episode IDs within a collector. A started-episode count requires at least one actual step.

The CPU rollout buffer stores both observations in `(T, B, 10, N, N)` and both masks in `(T, B, N*N)`. Actions, rewards, old log probabilities, entropy, end flags, episode IDs and placement depths use `(T, B)`. End reasons and the policy identity accompany the numeric arrays. Flattening returns detached copies in time-then-slot order. Values remain explicitly absent for this phase. The defaults of `B=32` and `T=64` give 2,048 actual transitions.

For each live state, the masked categorical distribution subtracts the largest legal logit and normalizes over legal actions. Illegal actions have zero mass and their logits receive zero gradient. Entropy in nats sums `-p * log(p)` over legal actions. Uniform legal has selected log probability `-log(k)` and entropy `log(k)` when there are `k` legal placements. Stochastic V2-D and random V1 sample at temperature 1. Greedy V2-D evaluates a deterministic action law with selected log probability and behavior entropy both zero. Its trajectories are excluded from PPO minibatches.

For a live continuing transition, `G[t] = r[t] + gamma * G[t+1]`. Natural termination uses `G[t] = r[t]`. External truncation replaces the continuation target with the value of the preserved final state. A live horizon boundary uses the value of its next observation. The caller supplies those values explicitly. The collector uses undiscounted episode totals for outcome metrics and uses `gamma=1.0` for complete-episode Monte Carlo diagnostics. For a sparse terminal reward at episode length `L`, the first-state return is the terminal reward times `gamma**(L-1)`. A smaller discount attenuates later rewards and later penalties, changing the relative targets for long and short paths.

### Measured reward sparsity

Each of four policies completed 500 episodes per size using the same indexed layout schedule. The schedules contained 200 distinct layouts at size 4, 400 at size 5, and 500 each at sizes 6–8. The 10,000 episodes produced 49,252 real transitions. The totals include slower episodes that finished in the final partial batch. First-success indices and success gaps use schedule order. The fraction of rollout batches with a success uses elapsed 64-step collection windows, including the final partial window.

| Size | Uniform legal | Random V1 | V2-D stochastic | V2-D greedy |
|---|---:|---:|---:|---:|
| 4×4 | 38 | 16 | 482 | 494 |
| 5×5 | 10 | 12 | 418 | 473 |
| 6×6 | 1 | 4 | 368 | 461 |
| 7×7 | 1 | 0 | 289 | 446 |
| 8×8 | 0 | 0 | 226 | 416 |

At 8×8, stochastic V2-D observed positive rewards on 6.12% of transitions and 48.96% of transitions belonged to solved episodes. Greedy observed 10.64% and 85.09%, respectively. Both reached a solve in every measured 64-step collection window. Uniform and random V1 recorded zero solves there in 500 episodes each. The finite samples provide an empirical frequency. Conditional first-state returns for solved 8×8 trajectories were +1.0000, +0.9321, and +0.6983 at discounts of 1.0, 0.99, and 0.95. For failed stochastic V2-D trajectories the corresponding means were −1.0000, −0.9426, and −0.7398. Stochastic V2-D behavior entropy rose from 0.807 nats at size 4 to 1.485 at size 8 as the mean legal support grew.

The batched CUDA greedy policy matched all 3,164 validation actions, their board states and masks, and the final 360/500 solve count from Phase 7A. The training-layout reward study measures the collected experience distribution. The reserved RL benchmark is for a future independent comparison.

### Measured collection throughput

The benchmark measured 69,696 timed transitions over 45 cases. Each case used two 32-step rollouts after warmup. A separate profiled run measured environment execution, forward inference, masked sampling, transfers, and buffer storage.

| Board at 32 slots | Uniform CPU transitions/s | V2-D CPU transitions/s | V2-D CUDA transitions/s |
|---|---:|---:|---:|
| 4×4 | 940 | 1,295 | 872 |
| 6×6 | 1,324 | 1,051 | 854 |
| 8×8 | 1,169 | 1,122 | 808 |

Environment work was the largest profiled stage at 32 slots. At 8×8, the CPU neural case averaged 15.88 ms of environment work, 11.28 ms of inference, 0.56 ms of sampling and 0.65 ms of storage per batch. The CUDA case averaged 33.67 ms of environment work, 10.45 ms of inference, 2.82 ms of sampling, 1.52 ms host-to-device, 0.70 ms device-to-host and 1.49 ms of storage. At 64 slots, CUDA reached 1,251 transitions/s on 6×6 versus 1,200 on CPU, and the two devices were close on 8×8. The two timed repeats per case characterize this machine and workload.

The 32-slot, 64-step CPU buffers use 2.64 MiB at size 4, 5.84 MiB at size 6, and 10.32 MiB at size 8. These capacities include pre-step and post-step observations and masks and all numeric metadata. CUDA inference peaked at 6.35 MiB allocated and 8.00 MiB reserved across timed cases.

### Actor-Critic integration design

Start with size-homogeneous CPU collection at `B=32` and `T=64`, and keep `gamma=1.0` for the initial short-episode baseline. Use a stochastic behavior policy and compute action log probabilities from the recorded masks. The Phase 7C critic supplies the live and truncated values. The next section reports collection performance with value prediction.

## Actor-Critic initialization and rollout values (Phase 7C)

The actor assigns scores to cells. The critic estimates the expected remaining return under the policy that will act on the board. A shared convolutional trunk computes a spatial representation once for the two readouts. The existing supervised model exposes the trunk through `forward_features()` and keeps its original parameter names and logits interface.

```mermaid
flowchart LR
    Input["Board features B × 10 × N × N"] --> Shared["Spatial stem and four residual blocks"]
    Shared --> Actor["1 × 1 actor head"]
    Actor --> Logits["Raw logits B × N²"]
    Logits --> Policy["Legal mask and categorical distribution"]
    Shared --> Pool["Global average and maximum pooling"]
    Pool --> Hidden["Concatenate and apply Linear 128 → 64 + ReLU"]
    Hidden --> Value["Linear 64 → 1 · values B"]
```

The shared backbone has **301,824** parameters, the actor head **65**, and the critic **8,321**. The combined model has **310,210** parameters (**1,240,840 FP32 bytes**). The single-cell pooling outputs reduce each of the 64 channels independently. The critic uses the pooled average and maximum together. Its final scalar is unconstrained. The expected undiscounted return under the current terminal rewards lies in `[-1, 1]`, and initial predictions can lie outside that interval.

Random initialization retains the supervised actor initialization strategy. Transfer validates the portable V2-D files and copies the source actor into independent storage. The critic has its own local RNG and defaults to seed 43. Its hidden layer uses Kaiming initialization for ReLU. Its output uses a normal distribution with standard deviation `0.01 / sqrt(critic_hidden)` and zero bias, to start near zero while preserving a gradient path to the shared features. Constructors preserve the caller's random stream.

`get_action_and_value` either samples from the masked distribution or reevaluates supplied legal actions. In both cases it returns action IDs, selected-action log probabilities, entropy and values. Reevaluation retains the autograd graph. Explicit greedy evaluation uses the actor path and remains ineligible for PPO minibatches.

The inference replica owns an independent copy of both heads and the backbone. Synchronize it at a rollout boundary by copying the canonical instance's tensors and updating the tensor-derived policy version. Whole rollouts use one version. The tensor-only checkpoint stores the actor architecture, critic dimensions and seed, construction provenance, feature-schema version, and policy fingerprint. The retained checkpoint represents a pretrained actor with an untrained critic.

The buffer stores detached `values` and `next_values` with shape `(T, B)`. A continuing transition takes its successor estimate from the next policy forward on the same episode. Natural termination uses zero. External truncation and a live final horizon step use a value-only pass on the true post-step observation. Reset observations belong to the new episode. Policies without a critic retain absent value fields, and live return calculations still require explicit values.

The CUDA validation run matched **360/500** solves and **3,164/3,164** archived actions, with exact raw logits on every visited state. CPU and CUDA transfer checks on recorded board observations also matched probabilities and selected log probabilities exactly on each device. Checkpoint round trips were bitwise identical when evaluated on the same device. With TF32 disabled, the synchronized CPU and CUDA instances differed by at most **1.05e-5** in logits and **2.33e-8** in value on the measured validation batch. Backward checks connected the backbone and actor head for an actor-only objective, the backbone and critic for a critic-only objective, and all groups for a combined objective. Every measured gradient was finite and parameters remained unchanged.

Across **160 complete stochastic V2-D training episodes** and **911 states**, the critic predicted a mean of **0.01386** with population standard deviation **0.00660**, ranging from **−0.00469** to **0.03198**. The mean episode return was **0.425**, MSE against completed-episode Monte Carlo returns was **0.98763**, MAE was **0.99370**, and explained variance was **0.00180**. These measurements characterize an untrained critic. The targets use the observed terminal rewards.

### Measured Actor-Critic performance

The microbenchmark covered all 30 combinations of device, board size and batch size, with nine timed repetitions after three warmups. Inputs were resident on the device. On 8×8 with batch 32, the synchronized median latencies were:

| Device | Actor (ms) | Critic (ms) | Both (ms) | Masked sample (ms) | Forward and backward (ms) |
|---|---:|---:|---:|---:|---:|
| CPU | 15.88 | 11.28 | 14.00 | 14.46 | 75.50 |
| CUDA | 6.58 | 5.12 | 10.83 | 18.46 | 48.91 |

At 8×8 and batch 128, combined forward throughput was **3,173 samples/s on CPU** and **18,034 samples/s on CUDA**. CUDA peaked at **108.69 MiB allocated** and **148.00 MiB reserved** across microbenchmarks. Reserved memory measures the allocator's cache and live allocations.

Collection covered **86,016 timed transitions** across 18 cases using two 64-step rollouts per case after warmup. At 32 slots the median results were:

| Board | CPU transitions/s | CUDA transitions/s | CPU episodes/s | CUDA episodes/s |
|---|---:|---:|---:|---:|
| 4×4 | 1,096 | 580 | 275 | 145 |
| 6×6 | 974 | 895 | 170 | 156 |
| 8×8 | 932 | 597 | 124 | 80 |

At size 8 and 32 slots, CPU profiling measured 22.07 ms of environment work, 17.89 ms of model inference, 1.22 ms of buffer copying, and 2.33 ms of critic boundary work per vector step. CUDA profiling measured 21.16, 6.57, 1.12, and 1.40 ms respectively, with 1.78 ms of transfers. The profiles come from separate short runs and the boundary timings include their own transfers. The default size-8 buffer occupies **10.34 MiB**. CUDA collection peaked at **72.57 MiB allocated** and **148.00 MiB reserved**, measured after the microbenchmarks on the same process.

For the initial PPO baseline, use **32 CPU slots × 64 steps** and keep the existing count of 2,048 transitions per rollout. CPU collection led at 32 slots on all measured sizes. At 64 slots, CPU led on sizes 4 and 6, while CUDA led on size 8 at **1,178 transitions/s** versus **1,007**. Recheck those larger cases under matching sample budgets once PPO adds optimization and periodic replica synchronization.

## Bounded PPO diagnostics (Phase 7D)

The experiment starts from the Phase 7C pretrained actor with an untrained critic. The model, observable inputs and sparse rewards are unchanged. No expert action enters the reinforcement learning objective. All updates use 6×6 training geometry from v1.0. The two greedy checks use the same 100 validation indices.

### From rewards to a policy gradient

For a sampled move, the policy gradient weights the derivative of its log probability by its advantage. A positive advantage favors increasing its probability. A negative one favors decreasing it. The critic supplies a state-dependent baseline. The following estimates are detached from the gradient graph.

```text
δ[t] = reward[t] + γ (1 − terminated[t]) next_value[t] − old_value[t]
c[t] = 1 − (terminated[t] OR truncated[t])
A[T] = 0
A[t] = δ[t] + γ λ c[t] A[t+1]
target[t] = old_value[t] + A[t]
```

Expanding the last recurrence yields the sum of successive TD errors weighted by powers of γλ until a reset or horizon. At λ = 0 only the one-step residual remains. At λ = 1 the interior value terms cancel when each successor matches the next prediction. Adding back the starting value then recovers the discounted Monte Carlo return on a complete episode. A live horizon retains the final bootstrap. A time limit uses the true last board's value and cuts the trace before the next episode.

With γ = 1, λ = 0.95, rewards [0, 0, 0, 1] and predictions [0.2, 0.4, 0.6, 0.8], the four residuals are 0.2. The raw advantages are [0.741975, 0.5705, 0.39, 0.2]. The targets are [0.941975, 0.9705, 0.99, 1]. The code computes targets first, then centers advantages across the entire rollout and divides by the population standard deviation plus 1e-8. Identical inputs yield exactly zero. Only the policy receives normalized advantages.

### Clipping and monitoring

```text
d = log π_new(a|s,mask) − stored_log_π_behavior(a|s,mask)
r = exp(d)
L_policy = −mean(min(r A_normalized, clamp(r, 1−ε, 1+ε) A_normalized))
L_value = mean((V_new − target)²)
H = mean(−sum_legal π_new log π_new)
L = L_policy + 0.5 L_value − 0.01 H
```

The lower of the two signed surrogates removes incentives for favorable moves past the clip point. For ε = 0.2, ratios [1.5, 0.5] give [2.4, 1.0] for advantage +2 and [−3.0, −1.6] for −2. Their negative mean is +0.3. A single legal action has zero entropy. Illegal actions have zero probability. The critic loss has no additional half factor. Optional value clipping uses the worse squared error between the raw prediction and the prediction limited to the old value ± ε. It was disabled throughout.

The clip fraction counts ratios outside [0.8, 1.2]. Sampled approximate KL is the mean of `expm1(d) − d`, nonnegative by convexity. The signed mean of −d is also logged. Exact forward KL sums the frozen behavior probabilities times log probability differences over every legal action and averages over recorded states. These measures can differ because a sampled action represents only one draw. Explained variance is one minus the population variance of prediction errors divided by target variance. Constant targets give an undefined result recorded as null.

After **every Adam step**, reevaluate that minibatch. Stop the remaining epochs for this rollout if the new sampled approximate KL **exceeds 0.02**. Keep the step. The threshold cannot guarantee a bound on divergence. A null threshold disables stopping. Minibatch means in JSON describe pre-step losses and gradients. The initial and final sections rescore all 2,048 states against frozen rollout targets.

### Ownership and recovery

The trainer synchronizes the CPU replica once before collection and checks the SHA-256 of model tensors. A single stochastic buffer belongs to one trainer and one version. Its action masks must match the observable legal plane. The trainer checks the initial log probabilities and predictions against stored CPU scores within 1e-4. It retains the measured CPU log probabilities as denominators. Replaying the frozen replica at collection width supplies the diagnostic categorical reference.

Each seeded permutation visits every index once unless KL interrupts the epoch. The default is four epochs of 16 minibatches of 128. Adam uses learning rate 3e-5 and epsilon 1e-5. Nonfinite losses or gradient norms abort before the step. The joint gradient norm is clipped to 0.5. A completed cycle advances the counter and publishes the new tensor fingerprint. The next collection keeps unfinished boards and uses fresh actions. An interrupted trainer cannot publish a partial update checkpoint.

`save_ppo` writes a new file atomically. `restore_ppo` uses tensor-safe loading, validates provenance, schema, reward contract, counters, model identity and Adam settings, then restores the model, Adam, Python, NumPy, PyTorch, sampling and shuffling streams. Reset-on-resume discards live boards and unfinished episode statistics. New per-slot streams derive from the original seed and completed cycle count. Independent restores agree on the small deterministic fixture. An uninterrupted run retains its live environments and can diverge from a resumed run.

### Measured results

Seed 42 used four CPU threads and FP32 CUDA optimization on the RTX A500 Laptop GPU. The first CPU/CUDA probability ratios ranged from 0.99999475 to 1.00000358. Maximum logit and value differences were 1.72e-5 and 3.35e-8. The first isolated rollout completed 348 episodes, with 270 successes and 78 failures. Raw advantage mean and population SD were 0.51615 and 0.70444. Normalized mean was 5.59e-9 and SD was 1.

The first update stopped at step 26 on minibatch KL 0.020666. All 26 gradient norms exceeded the clip threshold, ranging from 8.268 to 14.504 with mean 11.740. The backbone, actor head and critic head moved by L2 norms 0.092462, 0.001560 and 0.036421. Fixed-rollout critic MSE fell from 0.76264 to 0.68062 as mean prediction rose from 0.01481 to 0.10170 toward target mean 0.53096. Explained variance remained near zero. Entropy fell from 1.18865 to 1.16519 nats. Final approximate KL was 0.01045, exact KL 0.00588 and clip fraction 8.25%.

Four independent copies used the same first four shuffled minibatches. The initial shared actor and critic gradient cosine was −0.00669. The table gives first-step norms before clipping and outcomes after four steps against the same-device initial model.

| Objective | Backbone | Actor head | Critic head | Exact KL | Greedy agreement | MSE |
|---|---:|---:|---:|---:|---:|---:|
| Policy only | 2.916 | 0.499 | 0 | 0.001087 | 94.09% | 0.76321 |
| Critic with backbone | 0.168 | 0 | 21.101 | 0.000887 | 96.24% | 0.74615 |
| Critic head only | 0 | 0 | 21.101 | 0 | 100% | 0.74964 |
| Combined | 2.916 | 0.494 | 10.551 | 0.000919 | 94.43% | 0.74987 |

Shared critic gradients moved the actor despite a nearly orthogonal initial gradient direction. Freezing the backbone preserved actor logits exactly. These measurements establish interaction but cannot attribute the validation change to one loss.

The separate five-cycle experiment started fresh. Training outcomes count episodes finishing during each cycle. Some began under a previous policy. Entropy, KL and explained variance below use the final model for each cycle on its own fixed rollout.

| Cycle | Solved | Mean return | Steps | Entropy | Approx KL | Exact KL | Explained variance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 270/348 | 0.552 | 26 | 1.1652 | 0.01045 | 0.00588 | −0.00070 |
| 2 | 270/350 | 0.543 | 64 | 1.1720 | 0.01515 | 0.01026 | 0.00282 |
| 3 | 272/357 | 0.524 | 22 | 1.1410 | 0.01148 | 0.00549 | −0.00109 |
| 4 | 262/360 | 0.456 | 26 | 1.1186 | 0.01689 | 0.00808 | 0.00149 |
| 5 | 281/352 | 0.597 | 53 | 1.1399 | 0.01469 | 0.00990 | 0.00610 |

Greedy validation fell from **86/100 to 81/100** after 191 updates on 10,240 transitions. Five solves were lost and none gained. The diagnostic models remain separate from V2-D.

### Performance and next experiment

Each benchmark used an isolated model with identical rollout tensor hashes. CUDA synchronization brackets the timers. End-to-end throughput includes synchronization, collection and the whole update, including fixed-state rescoring. Step throughput uses the optimization loop only. The single-cycle comparison has different early stops and includes first-use costs.

| Batch | Steps | Mean step ms | Optimization s | Transitions/s | Steps/s | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 33 | 74.89 | 2.474 | 331.6 | 13.34 | 85.56 / 106 |
| 128 | 26 | 66.37 | 1.728 | 382.0 | 15.05 | 97.24 / 120 |
| 256 | 32 | 74.14 | 2.376 | 374.5 | 13.47 | 120.78 / 140 |

At 128, synchronization took 76.65 ms, collection 2.339 s, CPU GAE and normalization 4.64 ms, and transfer 9.39 ms. The complete update took 2.945 s and the whole cycle took 5.361 s. Adam state occupied 2,481,812 bytes.

For a future controlled comparison, keep the 32 × 64 collection budget, batch 128, sparse rewards and the measured configuration as the baseline. Predeclare paired validation, multiple seeds and a regression criterion. Compare a smaller actor update budget and a separate critic-head-only warm-up arm against that baseline before scaling up. No warm-up or hyperparameter change was adopted from this run. Phase 7E remains pending.

## Neural-guided search (Phase 7H.1)

The `search` package sits above the engine, the Phase 2A row selector and portable
inference. `Policy.load` verifies a named export and keeps the model resident.
`Policy.rank_batch` uses the legal plane of schema 1 with the existing masked
softmax. An empty action mask needs no network call during search. Beam search
groups live boards at one depth in a single homogeneous batch. DFS ranks only
the current state. Both use the same legal ordering and replay contract.

`search(board, config, policy)` creates a private search context with one
oriented region map. Each child adds a legal placement to an independent copy.
Prefilled cells are part of the initial occupancy key. DFS stores exhausted
keys and beam stores the best path per key in the next layer. A separate
optional cache maps occupancies to rankings. No mutable state crosses calls.

Classical and hybrid search share `BacktrackingSolver.choose_row`, including
the original row, column and region feasibility checks. Both use the same
budgeted DFS traversal as the other depth-first methods. Only the hybrid
reorders MRV candidates with a neural forward pass. A result carries the
configuration, model name, status, counters, optional events and a verified
sequence of new action IDs. See [Phase 7H.1](phase7h1.md) for the proof
conditions, complexity, exact accounting and validation smoke results.

## Search deployment profile (Phase 7H.2)

The [CPU deployment profile](../configs/search/phase7h2.json) uses classical
MRV through the same budgeted search interface. It needs only the current
board and engine. Neural modes use the existing verified V2-D export,
loaded once per process. The optional V2-D top-3 cascade runs classical
MRV on the original board after restricted or budget exhaustion, with the
time left in the overall deadline. Results preserve each stage's status
and which stage produced the verified solution.

The benchmark runner is outside the search package. It keeps the size-stratified
evaluation, checkpointed measurement records and interactive report out of the
runtime path. The consumed benchmark is excluded from further selection.
See the [benchmark protocol and evidence](phase7h2.md).

## Local play (Phase 8A)

Vite serves the client on loopback and forwards relative API requests to one
Uvicorn worker. FastAPI runs the bounded generator in a synchronous route
outside the session lock. The generator checks uniqueness and rejects consumed
layout identities. Only the empty PuzzleBoard enters the session store.
The engine reports dead ends from the current mask. Play never calls the
neural ranking or search deployment paths.

For each change the server locks the store, checks the supplied revision,
applies the move or history operation, and builds a response from an explicit
list of public fields. Board copies share immutable geometry. A rejected move
leaves history, counters and revision intact. The lock covers only short
operations. The in-memory sessions belong to this process and disappear on exit.

React renders each accepted snapshot, computes edges from adjacent region IDs,
and keeps the clock, focus, notes and theme local. A request in progress blocks
further moves and creation. A stale revision triggers a read before another
move can be made. See [API and measurements](phase8a.md) and the
[observable browser interface](browser-contract.md).

## Local browser automation (Phase 8B)

The Python automation package owns browser contexts and uses the local DOM as
its input boundary. A single read-only snapshot captures the idle board,
progress, tools and status together. The extractor indexes cells by the
documented coordinates. An immutable observation reconstructs an independent
`PuzzleBoard` using engine checks for layout connectivity and placements.

The runner accepts a solver callable over a board copy. The default callable
uses the Phase 7H.2 classical MRV profile. The runner privately replays the
entire returned sequence before passing it to the executor.

The executor scopes each cell click to the observed session, revision, active
tool and empty target. It waits for a settled revision, checks the rendered
state against its engine prediction and confirms the visible win dialog. A
timeout triggers a bounded re-observation. An unconfirmed or divergent update
ends the episode with an observation and a screenshot when the page is
available. See [Phase 8B](phase8b.md).

## Browser policy integration (Phase 8C)

The Python process owns an `Actors` cache keyed by portable identity. Each
resident actor is a frozen spatial policy. The process shares weights across
episodes and starts a private sampling stream for each sampled episode.
Neither the app nor the policy receives any answer data.

- Live inference reconstructs the current checked DOM snapshot and encodes
  schema 1. The legal ranking supplies either the maximum or a seeded draw.
  The next input comes from the rendered acknowledgment of the previous click.
- Hybrid MRV supplies the same actor to Phase 7H search. MRV chooses a row,
  then the model orders its legal candidates. The search may backtrack privately.
  The final path indexes the actual ranking events and optional per-node timings,
  avoiding extra forward calls during execution.
- Both paths enter the Phase 8B executor, which reads again before clicking.
  A changed session, layout, revision, queen set, note set or status stops the
  placement. A confirmed legal action can still lead to a policy dead end.

The [matched study](phase8c.md) freezes geometry and assignments outside
the execution loop. The runner checks each rendered layout before inference
or planning. A separate reporting command replays saved observations and
performs paired comparisons without loading training data.

## Interactive AI Lab (Phase 8D)

The Lab uses FastAPI directly. Both the browser runner and the Lab import the
same actor selection, sampling and planning code from `search/actors.py`.
The browser modules retain their public imports and click telemetry.
The Lab service has no Playwright dependency. One process-local lock serializes
CPU recordings and first use of each verified export. Session lookup and
revision checks happen under the existing short-lived store lock before and
after processing. Each requested solver receives a separate board copy.

The Lab adapter captures real pre-action rankings and per-node timings.
Replaying the bounded MRV events on an engine copy associates each attempted
placement with its parent path. The verified solution indexes that same
evidence. Failed branches remain available in a separate exploration track.
No second network pass is needed. React plays the recorded arrays by index
and leaves the session unchanged. See the [API, limits and interpretation
guide](phase8d.md).

## Screenshot geometry (Phase 9A)

The [vision pipeline](phase9a.md) has three independent boundaries.

1. The collector uses the loopback Playwright context, with an optional device
   scale factor. It groups captures by canonical layout and records browser
   rectangles from the rendered viewport. These labels stay in ignored manifests.
2. `vision.detect` accepts uint8 BGR or grayscale pixels and optional settings.
   It tests dark outlines for square geometry, estimates the frame thickness,
   and scores five possible grid pitches using both axes. A unique qualifying
   board yields a frame and row-major cells in continuous screenshot pixels.
   Rejections have no usable coordinates. The geometry detector imports no browser,
   application, model, engine or file-loading code.
3. The evaluator verifies content hashes, invokes the detector on decoded
   pixels, saves the decision, then compares it with independent labels.
   The gallery reuses these saved decisions. The standalone CLI performs
   image I/O and overlay drawing outside the detector.

The geometry utilities keep browser conversion explicit. For an uncropped
viewport use measured pixels per CSS unit on each axis. Scroll is already
incorporated in viewport-relative browser bounds. The detector has no input
for these scales and no path to a browser action.

## Visual state recognition (Phase 9B)

`vision.recognition.recognize(pixels, config)` calls the unchanged geometry
detector. For each cell a normalized crop supplies a background estimate,
foreground statistics and crown and mark comparisons. Each orthogonal
neighbor pair supplies separator evidence. A flood fill joins cells across
ordinary lines, then checks that every divider separates distinct components.
The engine checks region structure and replays queens in displayed row-major
order. No search or policy participates. A legal dead end remains observable.

Only accepted observations support `to_board()`. This creates an independent
engine board and leaves notes in the observation. Rejections retain available
evidence for inspection. The scripts own all file I/O, collection and scoring.
The [Phase 9B study](phase9b.md) separately measures downstream recognition
using DOM rectangles after recording the primary pixel-only predictions.

## Screenshot-to-solution pipeline (Phase 9C)

`vision.solution.solve_image` accepts encoded PNG or JPEG bytes and typed
solver options. It checks compressed size and header dimensions before OpenCV
and passes only decoded pixels to the frozen Phase 9B recognizer. The pipeline
creates an engine position from accepted recognition and separates queen
occupancy from notes. It takes terminal states directly from the engine and
routes nonterminal states through the resident Phase 8C actor selection or
the existing Phase 7H.2 MRV profile.

Neural live modes share the same one-action stepping code as the Lab. Hybrid
modes use search node timers without retaining the event trace. The solve
service replays the proposed sequence independently and returns geometry-backed
placements only after a verified completion. The annotation module works on a
copy of the source raster.

The CLI, Python library and local upload route use the same service. FastAPI
limits upload bytes in the stream, admits a single vision request against
existing Lab capacity, and processes the image in a worker thread outside the
Play session lock. See the [API contract](vision-api.md) and the
[integration evidence](phase9c.md).

## Autonomous Chrome agent (Phase 10A)

The [extension](extension-architecture.md) keeps run state and cancellation
in a Chrome side panel. A document-bound content script guards native Play
controls. Geometry comes from the current screenshot. The existing solve
service supports recognition alone, one masked decision, and complete plans.
Each placement requires a fresh visual check before another command.
The [matched benchmark](phase10a.md) uses Playwright only as a test harness
and independently scores the rendered board.

## Browser-native actor diagnostic (Phase 10C)

The [experimental page](phase10c.md) owns a dedicated module worker. Its structured
input consists of regions and placed queens. The TypeScript board checks connectivity
and legality, then emits contiguous schema 1 channels. A resident CPU WASM session
maps those features to FP32 logits. Legal-only postprocessing supplies probabilities,
entropy and ranked actions. Only the selected actor loads on demand. Session
release allows a later reload and closing the page ends the worker.

The build copies private exports from `extension/public/models`. Python separately
produces reference observations and scores recorded predictions. The toolbar,
production panel and Play adapter have no dependency on the diagnostic. Their
existing vision, search, backend, revision and [focus checks](phase10b.md) remain.

## Offline screenshot diagnostic (Phase 10D)

The [image path](phase10d.md) transfers an encoded buffer into that same worker.
The decoder bounds the header before Chrome allocates the full raster. The vision
modules receive only RGBA bytes, width and height. They score complete grids,
normalize cell crops, classify artwork and measure shared edges. A consistent
partition and valid placements are required before the worker invokes ONNX.
Player notes never enter the ten channels. Rejections carry reasons and timing
without authorizing any prediction or action.

The diagnostic client admits up to four pending calls. The worker serializes
model use and release. Cancel terminates the worker, rejects pending calls and
invalidates stale replies. The page requests preview pixels explicitly. Batch
checks receive only observations and predictions. Capture, reference labels,
Python comparisons and evaluation reports live in separate scripts. The
production toolbar, panel, manifest and backend are unchanged.

## Offline solving and search (Phase 10E)

The [six-mode diagnostic](phase10e.md) extends the same worker. A fresh Board
owns speculative placements. Classical search checks coverage of every required
row, column and region, then branches over the smallest unfilled row domain.
Hybrid modes retain every candidate and sort by globally masked actor rank.
Different branches choose different columns in the same row, which can never
converge while placements remain fixed. This makes the Python transposition
tables redundant for these two MRV algorithms. Live policies take one legal
action at a time, without lookahead. A separate replay starts from the original
observation. Only a solved replay exposes placements.

The page dispatches one job at a time from a four-entry queue. Cancelling
the active ID terminates the worker and discards its sessions. Other queued
requests survive. Trace storage is local to a request and capped at 256
decisions. Recognition, admission, search limits and verification are separate
failure boundaries. A browser solve never invokes the production HTTP client.

## Production browser-native agent (Phase 10F)

The side panel owns one [native runtime](../extension/src/native/runtime.ts)
and the agent owns the current run. Chrome grants temporary access through
the toolbar. An isolated, sequenced content port remains bound to the supported
main document. The capture retains its original dimensions. Only PNG bytes
move into the recognition worker. The panel validates the returned observation
and compares it with the previous expected position before planning or deciding.
No DOM board representation or solver output enters perception.

The same worker powers the diagnostic. It imports the WASM provider on demand.
Classical MRV can run with no model directory. One-step policies receive only
regions and queen IDs, plus a private step seed for sampling. Search returns
a complete plan that the panel independently replays. Click authorization stays
with the adapter. Every step uses the latest visual center, checks current page
identity and hit tests the intended cell. Cancellation invalidates the run and
interrupts active worker requests. See [lifetime and permissions](extension-architecture.md)
and [measured scope](phase10f.md). Python still serves game sessions, Lab and
research APIs. There is no production inference connection to those APIs.
