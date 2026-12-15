# Architecture

The repository uses a `src` layout so package imports resolve from the installed project rather than accidentally depending on the repository root.

- `environment`: validated region layouts, queen state, placement rules, action encoding, and ASCII rendering.
- `solvers`: expert search, bounded counting, and action replay. Puzzle generation is pending in Phase 2B.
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

`count_solutions(board, limit)` stops at a positive integer cutoff. A result below the cutoff is exact. A result equal to it guarantees at least that many completions. Existence uses limit 1 and uniqueness uses limit 2. A single solved board proves existence. Proving uniqueness also requires ruling out every other completion.

| Solve statistic | Counts |
|---|---|
| Nodes visited | Recursive entries, including the root and solved or pruned entries |
| Placements attempted | Child edges explored through legal placements |
| Backtracks | Explored edges whose child subtree returned zero solutions |
| Pruned branches | Visited positions rejected by an enabled forward check |
| Maximum depth | Most new placements on a visited path, with the input at depth zero |
| Elapsed seconds | Wall time from search setup through restoration and result snapshot creation, measured with `perf_counter()` |

For board size N and U unfilled rows, a node has at most as many children as unused columns. The tree has O(U!) nodes in the worst case. Each node or attempted placement uses O(N²) engine work, so overall worst-case time is O(N² · U!). The board, retained row candidates across the stack, and temporary grids use O(N²) peak space. Recursion depth is at most U. MRV and forward checking add scans per node in exchange for the possibility of visiting fewer nodes. The standalone benchmark reports both effects for a first-solution objective, including an unsolvable fixture that requires exhaustive search.
