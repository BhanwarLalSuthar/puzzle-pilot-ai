# Architecture

The repository uses a `src` layout so package imports resolve from the installed project rather than accidentally depending on the repository root.

- `environment`: validated region layouts, queen state, placement rules, action encoding, and ASCII rendering.
- `solvers`: expert search and puzzle generation (future phase).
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
