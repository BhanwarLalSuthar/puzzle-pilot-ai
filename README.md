# PuzzlePilot AI

PuzzlePilot AI is a learning-focused engineering project that will build a small model from scratch to solve original constraint-based logical puzzles inspired by Queens-style puzzles. It is intended as a practical portfolio project for Applied AI Engineer and Forward Deployed Engineer roles.

## Problem and learning goals

The long-term problem is to represent a puzzle's constraints, generate reliable examples, and train and evaluate a model that can produce valid solutions. The project will make each step inspectable: puzzle rules, expert solving, data quality, neural network behavior, training progress, and evaluation.

Learning goals include constraint modeling, search and solver design, supervised learning, fine-tuning and curriculum learning, reinforcement learning, experiment design, GPU-aware development, browser automation in a local environment, computer vision, and service/dashboard engineering.

## Architecture

The `src/puzzle_pilot` package contains the puzzle environment, solver, generator, NumPy data preparation, models, training, evaluation, reinforcement learning, neural-guided search and local play API. The React client lives in `web/`. Scripts support repeatable developer workflows. Tests protect behavior. Documentation records architecture and learning decisions.

## Technology stack

**Implemented in Phase 0:** Python, NumPy, PyTorch, pytest, Ruff, and a project-local virtual environment. PyTorch is configured for CUDA 12.8 and NVIDIA GPU use when a compatible wheel and driver are available.

Phase 7A adds base Gymnasium for the reinforcement learning environment and its API checker.

Phase 8A uses FastAPI and Uvicorn with React, TypeScript, Vite, Lucide and CSS. Phase 8B adds Python Playwright for local browser automation. Phase 9 uses optional CPU OpenCV for screenshot geometry, state recognition, and screenshot-to-solution. The Next.js dashboard remains future work.

## Windows installation

Use PowerShell from the repository root. The commands address `.venv` directly, so activation policy changes are unnecessary.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The CUDA-enabled PyTorch wheel bundles the CUDA runtime libraries it needs. Install and maintain a sufficiently recent NVIDIA display driver; do not install the standalone CUDA Toolkit for this project. The system CUDA version shown by `nvidia-smi` is the driver's supported CUDA level and can differ from the runtime bundled in PyTorch. The project targets Python 3.14 and must use a matching Windows wheel; if the requested wheel is unavailable from the official index, do not substitute a CPU build silently.

The pinned direct dependencies include NumPy 2.5.5, PyTorch 2.11.0, Gymnasium 1.4.0, pytest 9.2.0, and Ruff 0.17.7. Install the CUDA-enabled PyTorch wheel with the explicit command above before installing the requirements files, so pip recognizes the installed CUDA build. The driver currently reports CUDA 13.2 support. PyTorch uses its bundled CUDA 12.8 runtime.

## Play Regional Queens locally

The private [Chrome release candidate](docs/phase10g.md) includes a self-contained offline Regional Queens demo and both frozen actors. Install from the local archive with [Load unpacked](docs/release/INSTALL.md). Chrome runs the demo, recognition, inference and search without a game server. The React Play and AI Lab setup below uses the Python game API.

From a fresh clone, complete the Windows installation above and install Node.js 22.19.0. From the repository root, install the frontend from its lockfile and run the launcher.

```powershell
npm.cmd --prefix web ci
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_local_app.ps1
```

Open [PuzzlePilot](http://127.0.0.1:5173/) or a [repeatable 6×6 puzzle](http://127.0.0.1:5173/?size=6&seed=8). Click a square or use the arrow keys and Enter or Space. Change size to start a new puzzle. Press Ctrl+C in the launcher to stop both services. Refreshing the page starts a fresh session. No local datasets, model files or GPU are needed for play.

If a port is occupied, start an independent instance with `-WebPort 5175 -ApiPort 8002`. The launcher prints the active URLs and its local log directory once the frontend can reach API health. Use the printed frontend URL for browser checks, for example `--browser-url http://127.0.0.1:5175` with pytest.

For separate terminals, run one command in each from the repository root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn puzzle_pilot.api.app:app --app-dir src --host 127.0.0.1 --port 8000
npm.cmd --prefix web run dev
```

Check [API health](http://127.0.0.1:8000/api/health). The frontend proxies `/api` to this single local process. Keep both ports on loopback. See the [Phase 8A notes](docs/phase8a.md) and [DOM contract](docs/browser-contract.md).

### Explore the AI Lab

Open [AI Lab](http://127.0.0.1:5173/#lab) after starting both local services.
Classical MRV and human Play work from a fresh clone. For the neural modes, obtain the frozen exports from the project owner and copy the complete `puzzlepilot_v2_d` and `puzzlepilot_rl_p2` directories into `artifacts/`. Each contains `checksums.json`, `feature_schema.json`, `model.pt`, `model_card.md`, and `model_config.json`. The Git clone contains neither export. Supervised modes use V2-D and reinforcement modes use RL-P2. The API verifies the selected export at first use. [Phase 8E setup and verification](docs/phase8e.md)

Start with **Greedy solve**. Hover, focus or tap a legal cell to see its policy
probability. Use **Run**, **Pause**, the step buttons or the timeline to inspect
the recorded moves. Select **Dead end & recovery**, play Supervised AI, then try
Supervised + Search on the same puzzle. Switch to **Search exploration** to see
failed branches. **Compare** on **Policy split** shows two different outcomes.
See the [Lab guide](docs/phase8d.md) for seeds, limits and timing definitions.

For a focused UI check with both exports and installed Chrome, run the following
while the app is running. Video uses the existing local FFmpeg when available.

```powershell
.\.venv\Scripts\python.exe scripts/verify_lab.py --video
```

### Frontend checks

```powershell
npm.cmd --prefix web run lint
npm.cmd --prefix web run typecheck
npm.cmd --prefix web test
npm.cmd --prefix web run build
```

## Play with the Chrome extension

The [Phase 10F agent](docs/phase10f.md) scans, decides, searches and verifies
in Chrome. [Local Play](#play-regional-queens-locally) still needs its game
server. The extension needs no Python inference service, API port or OpenCV.
From the repository root in PowerShell, run

```powershell
npm.cmd --prefix extension ci
npm.cmd --prefix web ci
npm.cmd --prefix extension run build
```

Enable Developer mode at `chrome://extensions`, load `extension/dist` unpacked
and pin PuzzlePilot. Open local Play and click the icon on that tab. Check
**Vision ready** and **Local Play**, choose a solver and press **Start Agent**.
Capture starts unverified. Keep the whole board visible and the window focused.
**Pause**, **Resume**, **Stop** and **Take Over** leave existing placements intact.
Fast Solve works without model assets. Neural modes require the pinned browser
exports below. Each model loads on first use. No solver switches to Python.
See [installation and troubleshooting](docs/extension-installation.md) and
[extension architecture](docs/extension-architecture.md).

### Experimental offline solver and neural diagnostic

For a fresh checkout with both local inference-v1 packages and no existing
Phase 10C evidence, run these commands from the root
after installing the base environment and extension dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: onnx==1.24.0 onnxscript==0.7.2 onnxruntime==1.32.0
.\.venv\Scripts\python.exe scripts/export_browser_models.py
npm.cmd --prefix extension run build
```

Load or reload `extension/dist` unpacked. Open
`chrome-extension://joeoecaplfjmgkmfpopjpfoeloelflhp/diagnostic.html`,
choose an actor and board, then press **Run prediction**. This page works
offline with local structured examples or a local Play screenshot. To try
[Phase 10D](docs/phase10d.md), select an upright PNG or JPEG under **Or select a Play capture**
and run prediction. A local example is
`datasets/vision/phase9a/development/play-4-00-notes.png`. The blue outline
shows the frame. Red crosses indicate notes. **Clear** releases the preview
and returns to samples. Keep the generated build private because it can contain
both actors. See [Phase 10C](docs/phase10c.md) for reproduction and timings.

For a full [offline solve](docs/phase10e.md), choose **Solver** and **Solve locally**.
Classical works without model exports. Neural modes load the selected packaged
actor automatically. The separate prediction selector affects **Run prediction**
only. Inspect the decision trace or scrub **Replay**. Crowns show existing queens
and numbers show verified additions. A failed policy path has no replay plan.
Use **Cancel** to interrupt work. No game clicks or network service are involved.

## Run the local browser agent

Start both services using the local launcher above. The agent uses installed Chrome by default.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.66.1
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 6 --headed --delay-ms 350 --screenshot --keep-open
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --benchmark
.\.venv\Scripts\python.exe -m pytest -q tests\test_browser_live.py --live-browser
```

For managed Chromium, run `.\.venv\Scripts\python.exe -m playwright install chromium`, then
pass `--browser chromium` to the agent or `--browser-channel chromium` to live pytest runs.
The agent accepts `--width`, `--height`, `--timeout-ms`, `--seed`, and `--trace`.
The default is classical MRV. `--benchmark` runs the original [Phase 8B](docs/phase8b.md)
schedule and preserves existing measurements in `experiments/phase8b/` by writing
repeats to a timestamped sibling directory.

### Use the trained browser policies

Keep the same services running. Neural modes require the local inference-v1 export
in `artifacts/puzzlepilot_v2_d/` or `artifacts/puzzlepilot_rl_p2/`.

```powershell
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 7 --seed 83000 --solver supervised-greedy --headed --delay-ms 350 --verbose
.\.venv\Scripts\python.exe scripts\run_browser_agent.py --size 8 --solver rl-hybrid --headed --delay-ms 350
.\.venv\Scripts\python.exe -u scripts\benchmark_browser.py
.\.venv\Scripts\python.exe scripts\finish_browser_benchmark.py
```

Live modes choose one action from each rendered state and can reach a dead end.
Hybrid modes search first and play a verified plan. Demos go under
`experiments/phase8c/demos/`. The matched benchmark needs the saved Phase 8B
inventory and both exports. Run its first command again to resume, then use the
second to audit the saved observations and rebuild reports. See [Phase 8C](docs/phase8c.md)
for all six modes, sampling, video and the matched results.

## Detect a Play board in a screenshot

Save a viewport PNG with one complete, unobstructed Play board. From the
repository root, install the optional vision dependency in the existing
environment and replace `play.png` with your screenshot path.

```powershell
.\.venv\Scripts\python.exe -m pip install opencv-python==5.0.0.93
.\.venv\Scripts\python.exe scripts/detect_board.py play.png
```

Use only one OpenCV distribution per environment. This command needs no running
server or model. Look in `experiments/phase9a/standalone/` for a PNG overlay and
JSON with the status, evidence and accepted geometry in screenshot pixels.
The [Phase 9A guide](docs/phase9a.md) covers collection, evaluation, coordinate
conversion and limitations.

## Recognize a saved Play state

With the same optional OpenCV installation, run the following on a complete
viewport screenshot of one upright 4×4 through 8×8 Play board.

```powershell
.\.venv\Scripts\python.exe scripts/recognize_board.py --image play.png
```

The command prints a JSON summary and saves evidence and an overlay in
`experiments/phase9b/standalone/`. Only `RECOGNIZED` observations can be
converted to a fresh `PuzzleBoard`. Marks remain separate. The command works
offline and takes no game actions. See [Phase 9B](docs/phase9b.md) for the
frozen study, gallery and failure modes.

## Solve a saved Play screenshot

Install the same vision extra and submit one complete PNG or JPEG. Classical
MRV is the default. Neural modes use the verified local inference exports.

```powershell
.\.venv\Scripts\python.exe scripts/solve_screenshot.py --image "C:\Screenshots\Puzzle 6.png"
.\.venv\Scripts\python.exe scripts/solve_screenshot.py --image "C:\Screenshots\Puzzle 6.png" --solver supervised-hybrid --output "solution.png" --json "result.json"
.\.venv\Scripts\python.exe scripts/solve_screenshot.py --image "C:\Screenshots\Puzzle 6.png" --output "recognition.png" --debug recognition
```

The CLI exits with 0 for a verified solution, 2 for invalid input or output
errors, 3 for recognition rejection, and 4 for solver or verification failure.
The Python entry point is `puzzle_pilot.vision.solution.solve_image`. The
[local API](docs/vision-api.md) supports binary uploads and optional overlays.
See the [Phase 9C integration results](docs/phase9c.md).

## Verify the environment

```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff check .
.\.venv\Scripts\ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

The verification script prints system and package details, performs a CUDA matrix multiplication, and checks a small neural network's forward pass, gradients, and optimizer update. GPU verification is marked failed if CUDA is unavailable or a check fails.

## Run the puzzle engine demo

```powershell
.\.venv\Scripts\python.exe scripts/demo_puzzle.py
```

The engine supports square boards of size 4 and up and uses zero-based coordinates. A solution has one queen in each row, column, and orthogonally connected region. Queens cannot touch, including diagonally. Distant diagonal sharing is legal.

The demo shows placements, a rejected move, a flat Boolean action mask, a dead end, a solved board, and reset. On the supplied layout, the proposed last move at `(3, 2)` shares region 3 with `(2, 0)`. The demo preserves the supplied layout and uses a separate variant that assigns `(3, 2)` to region 2 for the completion walkthrough. See [engine architecture](docs/architecture.md) for state transitions, method behavior, and complexity.

## Run the expert solver

```powershell
.\.venv\Scripts\python.exe scripts/demo_solver.py
.\.venv\Scripts\python.exe scripts/benchmark_solver.py
```

`BacktrackingSolver().solve(board)` returns the first completion as an independent board, the actions needed to reach it, and search statistics. The default uses minimum remaining values (MRV) and forward checking on the CPU. `count_solutions(board, limit=2)` returns an exact count below the cutoff and a lower bound at the cutoff. Use `has_solution()` to check existence and `has_unique_solution()` to check uniqueness. See [solver design and counter definitions](docs/architecture.md#expert-solver-phase-2a).

## Generate puzzles

```powershell
.\.venv\Scripts\python.exe scripts/demo_generator.py
.\.venv\Scripts\python.exe scripts/benchmark_generator.py
.\.venv\Scripts\python.exe scripts/benchmark_generator.py --unprotected
```

```python
from puzzle_pilot.generation import PuzzleGenerator

generator = PuzzleGenerator(seed=42)
puzzle = generator.generate(size=6, require_unique=True, max_attempts=300)
batch = generator.generate_batch(5, size=6, max_attempts=300)
```

`puzzle.board` starts empty. The planted coordinates and replayable expert solution are separate fields. A single request raises `GenerationExhausted` if its budget runs out. The batch API returns the distinct puzzles it found with a stop reason and counters, including on partial completion. Distinctness covers rotations, reflections, and region relabeling within one batch.

The measured default run produced 20 unique puzzles at each size from 4×4 to 8×8. At size 8 the default found 20 in 119 attempts, while plain growth found zero in 500 attempts. Delaying some seed expansions improves the measured yield and favors layouts with singleton regions. See [generation design and benchmark methodology](docs/architecture.md#procedural-generation-phase-2b).

## Encode and sample puzzle states

```powershell
.\.venv\Scripts\python.exe scripts/demo_encoding.py
.\.venv\Scripts\python.exe scripts/benchmark_encoding.py
```

```python
from puzzle_pilot.data import VerifiedSolution, stratified_samples, trajectory_samples
from puzzle_pilot.generation import PuzzleGenerator

puzzle = PuzzleGenerator(seed=42).generate(size=6)
solution = VerifiedSolution.from_generated(puzzle)
trajectory = trajectory_samples(solution)
other_states = stratified_samples(
    solution, 8, seed=42, exclude=[sample.state_id for sample in trajectory]
)
```

Schema 1 represents the board as ten binary `float32` planes of shape `(10, N, N)`. Each label gives equal probability to all remaining solution queens. Trajectory samples also retain the expert's chosen action for single-action behavioural cloning. Features, targets, and identity metadata have separate fields. See [the feature and sampling contract](docs/architecture.md#state-encoding-and-policy-samples-phase-3a).

## Build and verify a dataset

```powershell
.\.venv\Scripts\python.exe scripts/build_dataset.py --config configs/datasets/pilot_v0_1.json
.\.venv\Scripts\python.exe scripts/verify_dataset.py --dataset datasets/v0.1 --deep
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset datasets/v0.1
```

Pilot v0.1 contains 500 canonical unique puzzles and 6,000 states, with 100 puzzles per size from 4×4 through 8×8. Every size has 80 training, 10 validation, and 10 test puzzles. Each puzzle contributes 12 distinct states, including every available placement depth and the empty board. The build command deep-verifies an existing output in place. An exhausted attempt or runtime budget reports incomplete counts and leaves the destination unpublished.

Use `--preserve-assignments <prior-dataset>` with a new output directory to retain prior puzzles and their split assignments when scaling. Independently built versions can share puzzles, so use canonical IDs when comparing versions. The [dataset storage and integrity contract](docs/architecture.md#versioned-datasets-phase-3b) describes the NPZ arrays, audit metadata, semantic fingerprint, and measured pilot statistics. `configs/datasets/training_v1_0.json` specifies the future 10,000-puzzle dataset.

## Load and evaluate the pilot

```powershell
.\.venv\Scripts\python.exe scripts/demo_dataloader.py
.\.venv\Scripts\python.exe scripts/benchmark_dataloader.py
.\.venv\Scripts\python.exe scripts/analyze_dataset_quality.py
.\.venv\Scripts\python.exe scripts/evaluate_baselines.py
.\.venv\Scripts\python.exe scripts/compare_generation_modes.py
```

```python
from puzzle_pilot.data.loaders import LoaderConfig, make_loaders, transfer_batch

loaders = make_loaders("datasets/v0.1", LoaderConfig(batch_size=32))
train = loaders["train"]
train.batch_sampler.set_epoch(0)
batch = transfer_batch(next(iter(train)), "cpu")
observation = batch["features"]
```

The dataset reads CPU tensors and caches compressed shards per process. Batches contain one board size, with feature shape `(B, 10, N, N)` and mask and target shapes `(B, N*N)`. The demo checks all 6,000 rows and transfers one batch of each size to CUDA when available. Start on Windows with batch size 32, zero workers, and unpinned memory. The measured loader comparison and evaluation protocols are in [the Phase 3C architecture notes](docs/architecture.md#pytorch-loading-and-evaluation-phase-3c).

The exploratory scripts score actions on train and validation and run whole-puzzle episodes on validation. Use `--json` for all quality and baseline groups. Test loading checks structure only. The matched generator experiment runs in memory with fixed candidate budgets.

## Inspect PuzzlePilot-Net V1

```powershell
.\.venv\Scripts\python.exe scripts/demo_model.py
.\.venv\Scripts\python.exe scripts/benchmark_model.py
.\.venv\Scripts\python.exe scripts/evaluate_untrained.py
```

The float32 policy maps `(B, 10, N, N)` observable features to `(B, N*N)` raw logits while preserving the board grid. It uses a 64-channel stem, four residual blocks with GroupNorm and ReLU, and a 1×1 policy head. The default seed is 42 and the model has **301,889 trainable parameters**. Use the separate masking functions to constrain action selection to the engine's legal moves. The demo verifies gradient flow with randomly initialized weights. See [the Phase 4 architecture and measurements](docs/architecture.md#puzzlepilot-net-v1-phase-4).

## Run supervised diagnostics

```powershell
.\.venv\Scripts\python.exe scripts/demo_training_step.py
.\.venv\Scripts\python.exe scripts/overfit_tiny_batch.py
.\.venv\Scripts\python.exe scripts/benchmark_training_step.py
```

Phase 5A adds FP32 supervised updates with legal masked cross-entropy, AdamW and gradient norm clipping. The demo makes one measured update and verifies that a temporary checkpoint reproduces a subsequent step. The fixed-batch diagnostic uses 32 distinct training states from 6×6 boards and saves sample IDs and measurements under `experiments/phase5a/`. The benchmark measures isolated full updates including transfer from the host. See [the mathematics, checkpoint format and measurements](docs/architecture.md#supervised-learning-primitives-phase-5a).

## Run the full supervised experiment

From the repository root, use the existing CUDA-enabled virtual environment and the v0.1 pilot. A fresh experiment profiles isolated updates, resets to seed 42, and records an untrained validation pass before the first optimizer update.

```powershell
.\.venv\Scripts\python.exe scripts/train_supervised.py --config configs/training/supervised_experiment_v1.json
.\.venv\Scripts\python.exe scripts/evaluate_supervised.py --run experiments/supervised_v1_seed42
.\.venv\Scripts\python.exe scripts/generate_training_report.py --run experiments/supervised_v1_seed42
```

Open `experiments/supervised_v1_seed42/training_report.html` directly in a browser. The run directory also has the exact settings, environment and revision, per-epoch CSV and JSONL logs, CUDA profile, and separate initial, best-KL, best-solve, and last checkpoints. A fresh invocation uses a timestamped directory if the default exists. Pass the printed directory to the evaluation and report commands.

Resume an interrupted run from its last completed epoch with `.\.venv\Scripts\python.exe scripts/train_supervised.py --resume experiments/supervised_v1_seed42`. Resumption restores AdamW, scheduler and patience state, RNG, and sampler epoch. [Experiment design, settings, and results](docs/architecture.md#full-supervised-experiment-phase-5b)

## Review the held-out evaluation

Phase 5C froze `best_kl.pt` at epoch 2 and confirmed its Phase 5B validation metrics before evaluating the v0.1 test split. It reached **98.50%** top-1 on 600 states and **36/50** greedy solves. The matched forced-move-first baseline solved **70.46%** of puzzle-weighted trials. The model’s paired advantage was **1.54 percentage points**, with a **95% interval of −12.06 to +15.02 points**. [Evaluation protocol and findings](docs/architecture.md#independent-held-out-evaluation-phase-5c)

Open `experiments/phase5c_heldout_seed42/evaluation_report.html` directly from disk. Use the outcome and board-size filters to find a puzzle, then step through or play the recorded trajectory. The toggles show probabilities, legal cells, the first incorrect placement, and the hidden reference solution. Regenerate the report from saved artifacts with the following command.

```powershell
.\.venv\Scripts\python.exe scripts/generate_evaluation_report.py
```

`scripts/evaluate_held_out.py --validate-only` checks the pipeline on validation. The completed test evaluation remains a historical benchmark. Its labels have been used, so future model development should use train and validation and reserve a new untouched benchmark for final evaluation.

## Build the Phase 6A development dataset

The Phase 6A configuration sets explicit size and split quotas. The generator uses independent development and reserved-test seeds and excludes all v0.1 canonical puzzle identities. The pool command writes a frozen generation plan and checkpoints each completed size. A repeat with the same plan can continue from those checkpoints.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_phase6a.py
.\.venv\Scripts\python.exe scripts/generate_phase6a_pool.py
.\.venv\Scripts\python.exe scripts/build_phase6a_dataset.py
.\.venv\Scripts\python.exe scripts/report_phase6a_dataset.py
```

The build uses the frozen epoch-2 model on new training puzzles and applies the lowest row-major correct action if the model proposes an incorrect placement. It combines these visited states with stratified examples and retains both provenances on shared states. Validation and reserved test use deterministic stratified sampling. The builder deep-verifies the staged dataset before publishing a new directory. The existing loader accepts complete schema-2 datasets and continues to support the v0.1 pilot. A partial build is diagnosable from its manifest and unavailable through the training loader.

Open `experiments/phase6a/dataset_quality_report.html` locally. Its training explorer filters by size, mode, singleton count, and intervention status. The replay uses a dashed outline for an incorrect model proposal and a solid outline for the action that was applied. [Dataset design and measured distributions](docs/architecture.md#fine-tuning-data-preparation-phase-6a)

The verified v1.0 build contains **5,000 puzzles and 79,456 states**, including 67,456 distinct training states and 6,000 states each for validation and reserved test. The frozen policy required **4,983 interventions across 27,200 decisions**. The verifier checked all splits for structural and expert consistency. The reserved benchmark remains unused for predictive evaluation.

## Run the controlled fine-tuning comparison

The two arms load epoch-2 V1 weights into independent models with fresh AdamW state. V2-A sees every row with stratified provenance. V2-B sees all distinct training rows. Both run for 4,500 full-network updates at a constant learning rate and share the same shuffled board-size sequence. Validation runs every 500 updates. A repeat invocation resumes an interrupted arm from its last completed validation checkpoint.

```powershell
.\.venv\Scripts\python.exe scripts/run_fine_tuning.py
.\.venv\Scripts\python.exe scripts/compare_fine_tuning.py
.\.venv\Scripts\python.exe scripts/generate_fine_tuning_report.py
```

Open `experiments/phase6b/fine_tuning_comparison.html` directly from disk for the paired results, training curves, and side-by-side validation replays. Use `scripts/run_fine_tuning.py --arm a` or `--arm b` to run or resume a specific arm. The comparison uses v1.0 validation for its primary result and v0.1 validation for a legacy regression check. The new reserved benchmark remains set aside for independent final evaluation.

At 4,500 updates, V2-A solved **350/500** and V2-B solved **352/500**, compared with **201/500** for frozen V1. The paired V2-B minus V2-A difference was **+0.40 points** with a **95% interval of −3.40 to +4.20 points**. Both fine-tuned models improved on this validation set. The run did not establish an incremental solve-rate advantage from adding the policy-only states. [Protocol and measured results](docs/architecture.md#controlled-full-network-fine-tuning-phase-6b)

## Run the multi-seed research matrix

Phase 6C uses seeds 42, 43, and 44. Conditions A and B repeat the stratified and combined-data comparison. C uses set NLL on the combined data, D uses an equal mixture of set NLL and the original cross-entropy, and E uses a fresh initialization with cross-entropy. Each run has 4,500 updates, batch size 32, and the same optimizer settings. Within each seed, B through E receive the identical ordered batches. Validated seed-42 A and B artifacts can be reused from Phase 6B.

```powershell
.\.venv\Scripts\python.exe scripts/run_research_matrix.py
.\.venv\Scripts\python.exe scripts/analyze_research_matrix.py
.\.venv\Scripts\python.exe scripts/generate_research_report.py
```

The matrix command resumes from committed validation windows and skips compatible finished runs. Open `experiments/phase6c/research_comparison.html` directly for the per-seed learning curves and matched comparisons. `experiments/phase6c/candidate.json` pins the representative checkpoint for Phase 6D. Candidate selection uses the mean final v1.0 validation solve rate and breaks ties with mean KL. Seed 42 represents the selected condition.

The completed matrix includes 13 new CUDA runs and two compatible Phase 6B runs. Hybrid D led with **72.53% mean validation solves**, followed by cross-entropy B at **70.20%**. The paired D minus B difference was **+2.33 percentage points** with a **95% puzzle-bootstrap interval of +0.47 to +4.27**. The final D seed-42 checkpoint solved **360/500** and is pinned for Phase 6D. [Protocol and measured results](docs/architecture.md#multi-seed-objective-and-initialization-ablations-phase-6c)

## Independent final supervised evaluation

Phase 6D uses the pinned V2-D checkpoint and the reserved v1.0 test benchmark. The capture command freezes the protocol and reproduces the archived validation results before recording held-out predictions. Completed captures are reused. The analysis and report can be regenerated from the saved logits, episode traces, and trial outcomes.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_supervised_final.py --validate-only
.\.venv\Scripts\python.exe scripts/evaluate_supervised_final.py
.\.venv\Scripts\python.exe scripts/analyze_supervised_final.py
```

Open `experiments/phase6d/supervised_final_report.html` locally for matched results, confidence and failure diagnostics, and synchronized V1 and V2-D replays. Use `--stage analysis`, `--stage export`, or `--stage report` with the analysis script to rerun an individual stage.

The portable model lives in `artifacts/puzzlepilot_v2_d/`. Pass a JSON file containing a square region matrix or an object with `regions` and an optional `placed` list of zero-based row-major action IDs.

```powershell
.\.venv\Scripts\python.exe scripts/predict_puzzle.py puzzle.json --device cpu
```

V2-D solved **348/500 test puzzles (69.60%)** and reached **98.60% top-1** across 6,000 test states. It led forced-move-first by **12.80 percentage points** (paired 95% interval **+8.25 to +17.36**). The preselected V2-D checkpoint remains the final supervised model. [Evaluation protocol and results](docs/architecture.md#independent-final-supervised-evaluation-phase-6d)

The v1.0 test benchmark has been used for final evaluation. Use train and validation for future development and keep its test failures out of future training. The [RL benchmark configuration](configs/datasets/v1.1_rl_benchmark.json) defines the v1.1 benchmark consumed in Phase 7G. Keep it closed to development.

## Run the reinforcement learning environment

```powershell
.\.venv\Scripts\python.exe scripts\demo_rl_environment.py
.\.venv\Scripts\python.exe scripts\verify_rl_environment.py
.\.venv\Scripts\python.exe scripts\benchmark_rl_environment.py
```

```python
from puzzle_pilot.rl import PuzzlePilotEnv
from puzzle_pilot.rl.agents import sample_legal_action

env = PuzzlePilotEnv(board_size=6)
env.action_space.seed(142)
obs, info = env.reset(seed=42)
finished = False
while not finished:
    action = sample_legal_action(env.action_space, info["action_mask"])
    obs, reward, terminated, truncated, info = env.step(action)
    finished = terminated or truncated
env.close()
```

Each environment has one fixed size from 4 through 8. Observations are contiguous `float32` arrays of shape `(10, N, N)` and actions are row-major IDs in `Discrete(N*N)`. The default source uses v1.0 training layouts. Choose `source="validation"` for separate development evaluation or pass `PuzzleSource.from_fixtures(N, layouts)` for an in-memory fixture. Use `reset(options={"puzzle_index": index})` to select an eligible layout and `render_mode="ansi"` for text rendering.

The checker passed at every supported size. Frozen V2-D reproduced **360/500** validation solves and matched **3,164** archived actions through the wrapper. A seeded legal random agent completed **500 episodes** on training layouts with **zero illegal placements**. The scripts save results under `experiments/phase7a/`. The validation command defaults to CUDA and supports `--device cpu` for a separate compatibility run. [Environment contract and measurements](docs/architecture.md#reinforcement-learning-environment-phase-7a)

## Collect and inspect reinforcement learning rollouts

```powershell
.\.venv\Scripts\python.exe scripts\demo_rollout.py
.\.venv\Scripts\python.exe scripts\analyze_reward_sparsity.py
.\.venv\Scripts\python.exe scripts\benchmark_rollout.py
.\.venv\Scripts\python.exe scripts\generate_rollout_report.py
```

The demo collects **2,048 real transitions** at 32 environments and 64 steps, then reproduces the **360/500** frozen V2-D validation result with batched inference. The matched reward study collected **10,000 completed episodes and 49,252 transitions** on training layouts. Across equal episode budgets by size, uniform legal solved **2.00%**, random V1 solved **1.28%**, stochastic V2-D solved **71.32%**, and greedy V2-D solved **91.60%**. Open `experiments/phase7b/rollout_analysis.html` to compare returns, inspect recorded trajectories, and see all 45 throughput cases. [Rollout contract and findings](docs/architecture.md#reinforcement-learning-rollouts-phase-7b)

## Inspect the initialized Actor-Critic

```powershell
.\.venv\Scripts\python.exe scripts\demo_actor_critic.py
.\.venv\Scripts\python.exe scripts\verify_actor_transfer.py
.\.venv\Scripts\python.exe scripts\benchmark_actor_critic.py
```

The Actor-Critic reuses the spatial policy backbone and adds a pooled value head. It has **310,210 parameters** and emits raw action logits and one scalar value per board. The pretrained actor reproduced **360/500** validation solves and all **3,164** archived actions. Value-aware collection records current and successor values in the same time-major rollout buffer. The artifact in `experiments/phase7c/pretrained_actor_untrained_critic.pt` contains a pretrained actor and a freshly initialized critic. The verification and benchmark JSON files record the measured results. [Architecture and value targets](docs/architecture.md#actor-critic-initialization-and-rollout-values-phase-7c)

## Run the bounded PPO diagnostics

The scripts use [the diagnostic configuration](configs/rl/ppo_diagnostic.json), the initialized Phase 7C checkpoint and the local v1.0 development inventory. Each experiment starts from the original weights. The smoke command performs exactly five cycles. The report command only reads recorded results and writes a standalone HTML file.

```powershell
.\.venv\Scripts\python.exe scripts\verify_ppo_math.py
.\.venv\Scripts\python.exe scripts\demo_ppo_update.py
.\.venv\Scripts\python.exe scripts\diagnose_critic_updates.py
.\.venv\Scripts\python.exe scripts\demo_ppo_update.py --smoke
.\.venv\Scripts\python.exe scripts\benchmark_ppo.py
.\.venv\Scripts\python.exe scripts\report_ppo.py
```

Open `experiments/phase7d/ppo_diagnostics.html` locally. The same ignored directory holds the JSON measurements and separate versioned checkpoints. The trainer collects 32 CPU slots for 64 steps and selects CUDA for optimization when available. Checkpoints restore Adam, model weights, random streams and counters at completed updates. Resuming starts new episodes in every slot.

See [the PPO derivation, measurement conventions and results](docs/architecture.md#bounded-ppo-diagnostics-phase-7d).

## Search with a frozen policy

Run the built-in 4×4 example, or pass a local JSON region matrix or an object with `regions` and `placed` action IDs. Neural runs need the matching local export under `artifacts/puzzlepilot_v2_d` or `artifacts/puzzlepilot_rl_p2`. CPU is the default. Use `--device cuda` for CUDA.

```powershell
.\.venv\Scripts\python.exe scripts/demo_neural_search.py
.\.venv\Scripts\python.exe scripts/demo_neural_search.py --model RL-P2 --strategy top_k --k 2 --trace
.\.venv\Scripts\python.exe scripts/demo_neural_search.py --strategy classical
.\.venv\Scripts\python.exe scripts/smoke_neural_search.py
```

The smoke command needs both exports and v1.0 validation. It writes the protocol, per-puzzle results and CSV summary under `experiments/phase7h1/`. Repeats use a new subdirectory. See [search guarantees, counters and results](docs/phase7h1.md).

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Environment and repository setup | Complete, reviewed |
| 1 | Puzzle rules and game engine | Complete |
| 2A | Expert solver | Complete |
| 2B | Puzzle generator | Complete |
| 3A | State encoding and in-memory policy samples | Complete |
| 3B | Dataset construction, group splits, serialization, and integrity | Complete |
| 3C | PyTorch loading, CUDA transfer, data quality, and observable baselines | Complete |
| 4 | PuzzlePilot-Net V1 architecture and untrained evaluation | Complete |
| 5A | Supervised loss, metrics, AdamW, single steps, and diagnostic learning | Complete, awaiting review |
| 5B | Full supervised training | Complete, awaiting review |
| 5C | Independent evaluation, paired uncertainty, failure analysis, and replay | Complete, awaiting review |
| 6A | Generation benchmark, verified development dataset, expert-corrected collection, and reserved benchmark | Complete, awaiting review |
| 6B | Controlled full-network fine-tuning and paired comparison | Complete, awaiting review |
| 6C | Multi-seed loss and initialization ablations, research report, and candidate selection | Complete, awaiting review |
| 6D | Independent final supervised evaluation, portable inference export, and RL benchmark configuration | Complete, awaiting review |
| 7A | Fixed-size Gymnasium environments, sparse rewards, and validation parity | Complete, awaiting review |
| 7B | Masked policy sampling, rollout collection, return diagnostics, and CPU/CUDA benchmarking | Complete, awaiting review |
| 7C | Actor-Critic architecture, frozen actor transfer, and rollout values | Complete, awaiting review |
| 7D | Masked PPO, GAE and bounded learning diagnostics | Complete, awaiting review |
| 7E.1 | [Controlled PPO stabilization](docs/phase7e1.md) | Complete, awaiting review |
| 7E.2 | [Reference regularization and critic isolation](docs/phase7e2.md) | Complete, awaiting review |
| 7E.3 | [Scratch PPO and fixed curriculum](docs/phase7e3.md) | Complete, awaiting review |
| 7F | [Full pretrained PPO comparison](docs/phase7f.md) | Complete, awaiting review |
| 7G | [Independent frozen evaluation](docs/phase7g.md) | Complete, awaiting review |
| 7H.1 | [Neural-guided search and validation smoke check](docs/phase7h1.md) | Complete, awaiting review |
| 7H.2 | [Search benchmarking, independent verification, and deployment selection](docs/phase7h2.md) | Complete, awaiting review |
| 8A | [Local Regional Queens application](docs/phase8a.md) | Complete, awaiting review |
| 8B | [Local Playwright automation](docs/phase8b.md) | Complete |
| 8C | [Live neural decisions and neural-guided planning in Chrome](docs/phase8c.md) | Complete |
| 8D | [Interactive AI Lab and neural decision visualization](docs/phase8d.md) | Complete, awaiting owner review |
| 8E | [Reliability, integration verification and product hardening](docs/phase8e.md) | Complete, awaiting owner review |
| 9A | [Screenshot dataset and board geometry](docs/phase9a.md) | Complete, awaiting owner review |
| 9B | [Pixel-only visual state recognition](docs/phase9b.md) | Complete, awaiting owner review |
| 9C | [Screenshot-to-solution and local vision API](docs/phase9c.md) | Complete, awaiting owner review |
| 10A | [Autonomous Chrome extension for local Play](docs/phase10a.md) | Complete, awaiting owner review |
| 10B | [Chrome agent reliability, recovery and usability](docs/phase10b.md) | Complete, awaiting owner review |
| 10C | [Offline Chrome neural inference feasibility](docs/phase10c.md) | Complete, awaiting owner review |
| 10D | [Offline screenshot recognition and neural prediction](docs/phase10d.md) | Complete, awaiting owner review |
| 10E | [Offline screenshot solving and verified replay](docs/phase10e.md) | Complete, awaiting owner review |
| 10F | [Browser-native autonomous Chrome agent](docs/phase10f.md) | Implemented, awaiting owner review |
| 10G | [Local release candidate and offline demonstration](docs/phase10g.md) | Local candidate, awaiting owner review |
| 10 | FastAPI and Next.js dashboard | Planned |
| 11 | Benchmarking, deployment, and documentation | Planned |

## Current progress

[Phase 10G](docs/phase10g.md) packages the Chrome extension, both frozen actors and the offline demo in a locally verified archive. The demo uses the same visual recognition and guarded execution as loopback Play.

[Phase 10F](docs/phase10f.md) connects the production Start Agent controls to
the offline worker. The local React game still uses FastAPI for game state.
Chrome verified 359 placements in 60 attempts, with 59 completions and one
RL greedy dead end. Windows foreground ownership was unconfirmed throughout
the shared-desktop check. See the phase report for the separate owner test.

[Phase 10E](docs/phase10e.md) reconstructed 100/100 fresh local screenshots
offline. Classical and both hybrid modes verified 100/100 each. V2-D greedy,
RL-P2 greedy and sampled RL-P2 verified 91, 90 and 84 respectively. All 35
policy dead ends were retained.

[Phase 10D](docs/phase10d.md) reconstructed 199/200 fresh Play screenshots
in Chrome. It rejected one ambiguous board and all 40 negatives. The diagnostic
ran both actors offline and matched the independent masks and features on all
199 accepted observations.

[Phase 10C](docs/phase10c.md) matched PyTorch features, masks, greedy actions
and ordered top-three rankings in 1,420 Chrome WASM comparisons. The separate
diagnostic leaves the [10B.1 foreground limitation](docs/phase10b.md#phase-10b1-focus-diagnosis) in place.

[Phase 9C](docs/phase9c.md) reconstructed 100/100 fresh local screenshots
and verified 556/600 solutions across six solver modes.

[Phase 9B](docs/phase9b.md) reconstructed all 300 supported screenshots
from 50 fresh Play layouts and rejected all 24 negatives in the frozen
local Chrome study. CPU median latency on positives was 51.49 ms.

[Phase 9A](docs/phase9a.md) localized all 80 supported screenshots and rejected
all 12 negatives in a frozen evaluation on local Chrome. The 80 positives
represent 20 distinct layouts. Geometry is independent of the Playwright agent.

[Phase 8D](docs/phase8d.md) adds CPU policy recordings, bounded search exploration and synchronized comparison in React. Play remains independent of inference.

[Phase 8C](docs/phase8c.md) connects both frozen actors to the local browser agent.
The matched development run uses 100
distinct puzzles across 800 isolated browser sessions.

[Phase 8A](docs/phase8a.md) adds human play from 4×4 through 8×8, with engine-validated moves, notes, history, a timer and light and dark themes. The browser has no solver integration.

[Phase 8B](docs/phase8b.md) adds a separate classical planning agent that observes the board and plays through the local UI using Playwright.

[Phase 7H.2](docs/phase7h2.md) benchmarked 17 configurations on all 500 v1.0 validation puzzles. Classical MRV and V2-D hybrid each solved 500/500 on the fresh v1.2_search benchmark, at median CPU latencies of 2.24 ms and 8.68 ms. The deployment profile defaults to classical MRV. The optional V2-D top-3 cascade solved 482 independently before classical fallback recovered the other 18. Open `experiments/phase7h2/search_benchmark.html` for the offline report.

[Phase 7H.1](docs/phase7h1.md) checked 13 configurations on the same 25 development boards. Each actor solved 18 greedily, 24 with top-2 DFS and 25 with top-3 DFS. Both complete neural methods and classical MRV also solved all 25 under the smoke limits. This small check leaves the Phase 7G deployment decision unchanged.

[Phase 7E.2](docs/phase7e2.md) reused three verified PPO-B controls and completed nine bounded runs. PPO-F combined a 0.1 reference KL penalty with critic feature detachment. It alone cleared both screens at 84% greedy on 6x6 and 70.8% overall, with 65.78% stochastic solves. Its greedy advantage over B remains uncertain. V2-D remains the supervised reference pending review. The local report is `experiments/phase7e2/ppo_preservation_report.html`. Both previous independent tests remain closed and the RL benchmark was reserved at this stage.

[Phase 7E.3](docs/phase7e3.md) completed six scratch PPO runs at 122,880 transitions each. Mixed training reached 7.47% final greedy validation and the fixed curriculum reached 3.40%. The 4×4 curriculum rate fell from 39.17% at stage end to 9.17% at the final budget. The report is `experiments/phase7e3/scratch_ppo_comparison.html`.

[Phase 7F](docs/phase7f.md) completed 737,280 pretrained PPO transitions. Greedy validation averaged 71.2% for RL-P1 and 73.0% for RL-P2 against 72.0% for V2-D. The paired interval for P2 includes zero. Stochastic completion rose from 53.33% to 60.64% for P2. The frozen rule selected P2 seed 42 at cycle 60. See `experiments/phase7f/pretrained_ppo_comparison.html` for the local report. Phase 7G evaluated the frozen candidate.

[Phase 7G](docs/phase7g.md) consumed 500 independent v1.1 puzzles. Keep V2-D for greedy deployment (384 solves vs 372 for RL-P2). RL-P2 improved sampled completion by 6.54 percentage points. Open `experiments/phase7g/final_rl_evaluation.html` offline. Use `load_artifact(Path("artifacts/puzzlepilot_rl_p2"))` from `puzzle_pilot.evaluation.inference_artifact` for the frozen actor.
