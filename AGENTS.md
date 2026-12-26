# PuzzlePilot AI Contributor Guide

## Project vision

Build a small AI model from scratch that learns to solve original constraint-based logical puzzles inspired by Queens-style puzzles. This is a learning-focused, production-quality portfolio project for Applied AI Engineer and Forward Deployed Engineer roles. Work is staged so that puzzle rules, expert solutions, datasets, models, and evaluation remain understandable and reproducible.

## Current phase and scope

**Phase 10G (private Chrome release candidate and offline demonstration) is implemented and awaiting owner review.** The v0.1 pilot and the v1.0 dataset are immutable local artifacts.

The engine uses zero-based coordinates and one queen per row, column, and region in a solved board. Only immediate neighbors conflict diagonally. Region validation checks structure and connectivity. The placement mask comes from the current board and uses row-major order. See [the engine architecture](docs/architecture.md) for the API and complexity.

The solver extends a copy of the current board and uses the engine as the source of placement rules. Preserve deterministic ordering, replayable expert actions, and independent permutation checks for small layouts. Treat bounded counts at the cutoff as lower bounds.

Generation uses local seeded randomness, bounded attempts, solver-verified counts, and canonical layout identities. Keep playable boards separate from solution metadata. Future dataset work must group equivalent layouts by canonical identity across splits and record the generation settings that affect puzzle diversity.

Feature schema 1 takes only observable board state. Keep solution targets, expert order, and identity metadata separate from model inputs. Verify uniqueness from an empty layout at the puzzle boundary and reuse that verification across states. Use oriented state identities for deduplication and canonical puzzle fingerprints for future split grouping.

Split canonical puzzles before sampling and keep their states together. Treat built datasets as immutable local artifacts. The Phase 3B builder can expand a dataset while retaining its assignments with `--preserve-assignments`. Phase 6A uses `configs/datasets/phase6a_v1_0.json` and excludes all v0.1 identities. Keep expert-corrected provenance in training sidecars keyed by state ID. Phase 6D consumed the 500-puzzle v1.0 test benchmark. Its failures are final evaluation evidence and are excluded from future training and model selection.

Keep loader batches homogeneous in board size and move only the current batch to the target device. Use train and validation for exploratory label analysis and validation for full-puzzle baseline rollouts. Reserve test labels for final evaluation. Report both action correctness and completion rate, with size, depth, and singleton breakdowns where applicable.

The policy takes only the observable feature tensor and returns one raw logit per cell in row-major order. Apply legal action masking separately and treat terminal rows as having no available action. Phase 4 measurements describe seeded, randomly initialized models and diagnostic gradients.

Supervised updates use legal masked soft targets, FP32, AdamW, and gradient norm clipping. Check loss and gradients before updating. Report cross-entropy alongside target entropy and KL divergence. Keep fixed-batch diagnostics separate from evaluation on held-out puzzles and record the dataset fingerprint in checkpoints.

The full experiment schedules and stops on sample-weighted validation KL. Track best observed KL and best greedy validation solve count independently, using lower KL to break solve ties. Resume from `last.pt` at the next deterministic sampler epoch.

Phase 5C used the v0.1 test labels once for independent evaluation of the frozen epoch-2 checkpoint. Keep those results as a historical benchmark. Use training and validation for future development, and reserve a new untouched benchmark for the next final evaluation. Pair results by puzzle and keep solution references outside policy inputs and recorded action selection.

Phase 6B initializes each arm from the original V1 tensors with fresh optimizer state. Keep final-budget comparisons separate from best-checkpoint comparisons. Treat v0.1 validation as a secondary regression check.

Phase 6C matches the ordered batches across the combined-data conditions within each seed and reports puzzle uncertainty separately from seed variability. The predeclared validation rule selected the final V2-D seed-42 checkpoint for Phase 6D. Its identity and hashes are recorded in `experiments/phase6c/candidate.json`.

Phase 6D records all held-out neural decisions before retrospective scoring, then publishes frozen inference weights separately from the original checkpoint. Regenerate statistics and the dashboard from saved observations. `configs/datasets/v1.1_rl_benchmark.json` defines the future independent RL benchmark with canonical exclusion of both prior datasets and future development boards. Phase 7G consumed this benchmark.

Phase 7A wraps `PuzzleBoard` in a fixed-size Gymnasium environment with the same observable feature encoder and legal masks. Train layouts supply the default source. Validation layouts require explicit selection. Sparse rewards depend on observable outcomes. Preserve the physical board observation and mask at truncation, and keep episode boundaries separate from board status. The portable V2-D reference reproduced 360/500 validation solves through the environment.

Phase 7B collects homogeneous synchronous rollouts under one identified behavior policy. Store each actual post-step observation and mask before resetting completed slots. Preserve live episodes across rollout horizons. Keep greedy evaluation outside PPO batches. Natural termination ends the return, while truncation and live horizon boundaries require explicit bootstrap values. The matched reward study uses v1.0 training layouts and frozen greedy parity uses validation.

Phase 7C adds a scalar value head to the existing spatial policy trunk. Transfer copies the frozen V2-D tensors into independent storage. Collectors reuse current values as the preceding successor values only for continuing episodes. Synchronize an independent CPU or CUDA policy replica between rollouts and keep the tensor-derived policy version with its experiences. The initialized artifact contains a pretrained actor and an untrained critic.

Phase 7D uses a fresh Phase 7C copy, stochastic CPU collection and FP32 Adam on CUDA when available. Keep the behavior log probabilities, masks, old values and raw GAE targets fixed throughout one update. Stop traces at either reset and bootstrap only nonterminal transitions. Restrict PPO to training layouts and synthetic fixtures. Preserve live environments between ordinary cycles. Checkpoint resume explicitly starts fresh environments. Keep the five-cycle diagnostic separate from the first isolated update, gradient comparisons and timing runs. Greedy 6×6 validation regressed from 86 to 81 of 100. Keep V2-D as the reference and leave further training for review.

Phase 7E.1 compares three conditions on seeds 42–44 with ten fresh PPO rollouts each. Preserve the [frozen study](docs/phase7e1.md), separate preliminary and diagnostic budgets, evaluation streams and per-puzzle pairing. Keep the original Phase 7C initialization and V2-D reference. Mark checkpoint recovery as reset-on-resume. Further training requires owner review.

Phase 7E.2 reuses verified PPO-B controls for the [factorial study](docs/phase7e2.md). Preserve the frozen V2-D actor, separate KL(current || V2-D) from historical KL(V2-D || current) and keep the behavior KL stop independent. Critic isolation detaches only value-head inputs. Keep completed-return diagnostics outside training. Checkpoint recovery resets environments. Further training requires owner review.

Phase 7E.3 trains paired random initializations using the [frozen scratch PPO protocol](docs/phase7e3.md). Preserve 24,576 real transitions per size, independent live size buckets, CPU sampling and shared-gradient FP32 CUDA PPO. Only v1.0 training geometry enters rollout collection. Replay the final checkpoints on development validation and keep completed-return critic diagnostics outside PPO. Recovery resets all size buckets. Further experiments require owner review.

Phase 7F completed the [pretrained comparison](docs/phase7f.md). Preserve six final budgets, their paired validation outcomes and the fixed selection rule. RL-P2 seed 42 at cycle 60 is the RL candidate in `experiments/phase7f/candidate.json`. V2-D remains the supervised reference. Intermediate best checkpoints are exploratory. The greedy interval includes zero.
Phase 7G completed the [independent evaluation](docs/phase7g.md). Preserve the consumed v1.1 benchmark and all recorded outcomes. Exclude its puzzles and failures from training, tuning and selection. Keep V2-D as the deployment reference and RL-P2 seed 42 cycle 60 as the frozen RL candidate. Use development boards for future work. Further experiments require owner review.

Phase 7H.1 adds [neural-guided search](docs/phase7h1.md). Keep occupancy keys, rankings and exhausted states private to one search on one oriented layout and policy. Verify completions by engine replay. Only unrestricted, fully exhausted DFS or MRV may prove unsolvability. Preserve the bounded 25-puzzle v1.0 validation smoke results as implementation checks. Keep all consumed benchmarks closed and wait for owner review before further experiments.

Phase 7H.2 freezes the [search deployment choices](docs/phase7h2.md) on v1.0 validation and consumes the canonically isolated v1.2_search benchmark. Use the version-controlled CPU deployment profile, retain separate neural and fallback counts, and preserve all independent results.

Phase 8A adds [local human play](docs/phase8a.md). Keep Vite and the single-process API on loopback. Generate fresh, unique boards and preserve the canonical exclusions for all consumed tests. Only PuzzleBoard can authorize changes or declare completion. Preserve revision checks and the [observable DOM contract](docs/browser-contract.md). Keep notes in React and answers out of responses and markup. Run the frontend checks in README.md when editing web/.

Phase 8B adds the [Python Playwright agent](docs/phase8b.md). Read only the rendered local game. Preserve the browser session and revision checks, independent reconstruction, full plan replay and single-click recovery. Keep seeded browser benchmarks and interaction fixtures separate.

Phase 8C integrates [frozen V2-D and RL-P2 actors](docs/phase8c.md). Keep classical MRV as the default. Live modes rank one observable state per click without lookahead, retries or rescue. Hybrid modes replay the complete plan before execution and use no fallback. Preserve the frozen 100-layout inventory, all 800 attempts and the distinction between policy dead ends and automation failures.

Phase 8D adds the [AI Lab](docs/phase8d.md). Keep human Play and browser automation independent of Lab recordings. Use the shared frozen actors and bounded search on revision-checked copies. Bind distributions to pre-placement states and preserve sampled paths, failures and planning events through replay. Keep the Supervised AI starting selection specific to the Lab. Run the focused Lab browser check after UI or recording changes.

Phase 8E hardens the [local integration](docs/phase8e.md). Preserve bounded sessions and recording work, discard superseded recordings, and reconcile an ambiguous Play mutation with one read. Verify both frozen exports separately from the UI.

Phase 9A adds [screenshot geometry](docs/phase9a.md). Keep production detection limited to pixels and detector settings. Keep DOM labels, image paths and scoring outside inference. Group all renderings by canonical layout. Preserve the frozen protocol, consumed evaluation corpus and predictions. Use development images for changes and new untouched groups for future evaluation. Await owner review before any later phase.

Phase 9B adds [visual state recognition](docs/phase9b.md). Pass only pixels and frozen settings to recognition. Keep the independent geometry diagnostic in evaluation. Reject uncertain states, preserve legal dead ends and keep notes outside PuzzleBoard. Preserve the consumed recognition-v1 evaluation groups and frozen reports. Use development images for iteration and fresh canonical groups for any new evaluation. Keep recognition independent of browser actions.

Phase 9C adds the [screenshot solve service](docs/phase9c.md) and [local vision API](docs/vision-api.md). Keep image upload and inference in memory. Replay independently before returning complete plans, preserve existing queens, and keep recognition uncertainty distinct from solver failure. Preserve the Phase 9C integration evidence.

Phase 10A adds the [local Chrome agent](docs/phase10a.md). Keep the panel in charge of run lifetime. Bind each action to a checked Play document, session, revision and fresh visual state. Use a single masked decision for live policies and replay-verified plans for search. Never retry an uncertain toggle. Keep the extension ID aligned with the vision origin restriction and Playwright confined to tests. Preserve matched evidence.

Phase 10B adds [agent reliability and recovery](docs/phase10b.md). Keep toolbar activation distinct from verified capture. Never probe capture for status. Bind each run to one document and worker generation, require explicit resumption, and finish read-only reconciliation before another run. Limit retries to observations. Preserve the five-layout verification and failure evidence, including the 10B.1 foreground interruptions. Use disposable Chrome profiles.

Phase 10C adds an [offline neural diagnostic](docs/phase10c.md) for structured boards. Keep it separate from production Play, capture and Python-backed decisions. Use only verified FP32 actors, extension-local WASM and development fixtures. Keep generated weights and evidence ignored. Verify the unpacked build offline and preserve exact schema, mask, terminal and action checks.

Phase 10D adds [offline Play screenshot recognition](docs/phase10d.md) to the diagnostic. Only raster pixels and dimensions enter recognition. Preserve rejection on ambiguous evidence, keep notes separate, and reuse Board. Keep the frozen 50-layout evaluation and 40 negatives closed. Use development screenshots for iteration and fresh canonical groups for further evaluation.

Phase 10E adds [offline solving and independent replay](docs/phase10e.md) to the diagnostic. Preserve complete MRV branching, global policy masking, private sampling streams, bounded traces and request cancellation. Only verified solutions carry placements. Preserve integration evidence and exclude the 50 new fingerprints from future independent checks. The original diagnostic measured offline file replay.

Phase 10F adds the [production native agent](docs/phase10f.md). Keep inference and screenshots extension-local. Use the shared worker, load pinned FP32 actors lazily and preserve the classical path without models. Preserve guarded clicks, bounded rescans, fresh observations on explicit resume and honest policy dead ends. Keep test-only fixtures outside the extension. Record Windows foreground separately from Chrome focus. Preserve the matched attempts and their fingerprints.

Phase 10G adds the [private release candidate](docs/phase10g.md). Keep the demo at its exact extension URL and bind controls to one document with the same guards as loopback Play. Keep answers out of packaged layouts and keep pixels as the only recognition input. Keep archives, models and evidence local and ignored. Preserve the 30 release attempts and separate Chrome focus from Windows foreground evidence. Further distribution and Phase 11 require owner review.

## Hardware and resource limits

- Windows with Python 3.14 and Node.js 22.
- Intel Core i7 (14 cores / 20 threads), 16 GB RAM.
- NVIDIA RTX A500 Laptop GPU, 4 GB VRAM; NVIDIA driver 596.71, reporting CUDA driver support 13.2 at setup inspection.
- Prefer small models, modest batch sizes, explicit device selection, and memory-aware experiments. Release temporary GPU allocations after checks. Do not require a separate CUDA Toolkit for official PyTorch wheels.

## Roadmap

0. Environment and repository setup.
1. Puzzle rules and game engine.
2. Expert solver (2A) and puzzle generator (2B).
3. State encoding and sampling (3A), followed by dataset work (3B and 3C).
4. Custom neural network architecture.
5. Supervised learning primitives (5A), followed by full training (5B) and evaluation (5C).
6. Fine-tuning dataset preparation (6A), matched fine-tuning (6B), multi-seed loss and initialization ablations (6C), and independent candidate evaluation (6D).
7. Reinforcement learning environment engineering (7A), rollout collection (7B), Actor-Critic transfer and value integration (7C), bounded PPO diagnostics (7D), controlled stabilization (7E.1), reference regularization and critic isolation (7E.2), scratch PPO schedule comparison (7E.3), full pretrained comparison (7F), and independent evaluation (7G).
   Phase 7H.1 adds deterministic search over frozen policies and a classical reference. Phase 7H.2 benchmarks and independently verifies the frozen deployment choices.
8. Local Regional Queens application (8A), Playwright automation confined to it (8B), trained browser policies (8C), interactive AI Lab (8D), and reliability verification (8E).
9. Computer vision using OpenCV, single-board localization and geometry (9A), followed by pixel-only state recognition (9B) and screenshot solving (9C).
10. Local Chrome agent (10A), reliability and recovery (10B), browser-native actor feasibility (10C), vision feasibility (10D), solving and search (10E), production integration (10F), and the private release candidate (10G). Dashboard work remains planned.
11. Benchmarking, deployment, and documentation.

## Engineering standards

- Use readable, modular Python with type hints and meaningful docstrings.
- Prefer simple, explicit designs over unnecessary abstractions.
- Keep dependencies free/open source and add them only when their phase needs them. Avoid paid APIs and cloud infrastructure.
- Preserve existing files and user changes. Do not claim unmeasured results.
- Explain consequential engineering choices and tradeoffs in project documentation or the change summary.

## Testing and quality

- Add automated tests for implemented behavior and run relevant tests when changing code.
- Use pytest for tests, Ruff for linting and formatting, and `pip check` for dependency consistency.
- Keep environment checks actionable and fail clearly when a required capability is unavailable.
- Do not add puzzle behavior or tests for unimplemented future phases.

## Reproducible AI experiments

- Set and record seeds for Python, NumPy, and PyTorch wherever randomness is used.
- Record configuration, dependency versions, hardware/device, dataset provenance/splits, and the exact command used for each experiment.
- Keep generated datasets, checkpoints, logs, and experiment outputs out of version control by default; preserve tracked placeholders as needed.
- Report actual measurements only. Never fabricate training results, evaluation scores, or GPU capability.
- Design future experiments for the 4 GB VRAM limit and record memory-relevant settings.

## Documentation and mentoring

- Keep README installation and verification instructions aligned with tested behavior.
- Document architecture boundaries, roadmap status, setup decisions, and useful learning notes.
- Clearly distinguish implemented functionality from plans.
- Work one phase at a time. Explain important concepts before implementing them and keep changes reviewable for a learner.

## Git workflow

- Inspect `git status` before editing and preserve uncommitted user work.
- Make focused changes and review the final diff/status.
- Do not commit or push unless the project owner explicitly asks.
- Do not introduce unrelated files or generated artifacts.
