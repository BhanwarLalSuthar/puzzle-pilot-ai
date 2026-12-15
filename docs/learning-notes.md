# Learning notes

Add concise notes here as concepts are introduced. For each topic, capture the problem it solves, the design choice made in this project, a small example, and any tradeoffs or follow-up questions.

## Phase 0

- A Python virtual environment isolates project dependencies from global Python packages.
- Official CUDA-enabled PyTorch wheels bundle the CUDA runtime libraries used by PyTorch. The NVIDIA driver is still installed at the system level; a separate CUDA Toolkit is generally only needed for compiling CUDA code.
- The `src` layout helps ensure tests exercise the package rather than importing files accidentally from the repository root.

## Phase 1

- A queen at `(0, 1)` on the demo board leaves action IDs `7, 8, 10, 11, 12, 14, 15` legal. For example, ID 7 decodes to row 1, column 3 on a board of size 4. A future policy can use these IDs to filter impossible actions before scoring or sampling a move.
- Structural validation and search answer different questions. Flood fill establishes that each region is connected. A legal move can still lead to a position with an empty placement mask.
- Rows, columns, and regions use count constraints. Eight shifted views of the queen matrix check immediate neighbors. This allows distant diagonal moves while giving placement, partial validation, and completion a shared set of rules.

## Phase 2A

- A legal placement can still be a bad move for reaching a solution. On the original layout, placing at `(0, 2)` is legal, but it leaves column 3 without a candidate. Forward checking detects that constraint before exploring children.
- Depth-first backtracking follows one choice until it finds a solution or exhausts that branch. MRV tries to expose hard choices early by selecting the row with the fewest candidates. Measure node counts and elapsed time together because inspecting more constraints at each node takes work.
- Finding a solution proves existence. Uniqueness requires ruling out a second solution. A count that reaches the cutoff can be used as a lower bound.
- Expert replay gives a future imitation learning system examples of feasible decisions in context. The successful sequence excludes failed attempts. The same position can have several moves that lead to a solution.
