# Development roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Environment, project structure, tooling, and documentation | Complete, reviewed |
| 1 | Region validation, queen placement, action masks, game status, ASCII demo, and tests | Complete |
| 2A | Expert solver, bounded counting, action replay, independent reference checks, and benchmark | Complete |
| 2B | Seeded puzzle generation, connected regions, uniqueness verification, canonical identities, and benchmark | Complete |
| 3A | Versioned NumPy features, verified policy targets, trajectory and subset sampling, and validation | Complete |
| 3B | Reproducible dataset builds, puzzle splits, NPZ serialization, integrity checks, and verified v0.1 pilot | Complete |
| 3C | PyTorch loading, CUDA transfer verification, dataset quality, and non-neural baselines | Complete |
| 4 | Spatial residual policy, action masking, diagnostic gradients, and untrained baselines | Complete |
| 5A | Masked soft loss, AdamW, clipping, one-step APIs, fixed-batch diagnostic, and checkpoints | Complete, awaiting review |
| 5B | Full supervised training, validation rollouts, resumable checkpoints, and local report | Complete, awaiting review |
| 5C | Frozen held-out evaluation, matched baselines, paired uncertainty, failure analysis, and replay | Complete, awaiting review |
| 6A | Generation benchmark, independent split inventory, expert-corrected states, and quality report | Complete, awaiting review |
| 6B | Matched full-network fine-tuning, paired validation, and legacy regression | Complete, awaiting review |
| 6C | Multi-seed loss and initialization ablations, research report, and checkpoint selection | Complete, awaiting review |
| 6D | Independent v1.0 evaluation, portable inference model, and v1.1 benchmark configuration | Complete, awaiting review |
| 7A | Gymnasium environment, sparse rewards, reproducible reset, and supervised parity | Complete, awaiting review |
| 7B | Synchronous rollout storage, masked sampling, discounted returns, and reward sparsity analysis | Complete, awaiting review |
| 7C | Actor-Critic transfer, critic diagnostics, value-aware rollouts, and CPU/CUDA profiling | Complete, awaiting review |
| 7D | GAE, clipped PPO, bounded updates, checkpoint recovery and diagnostics | Complete, awaiting review |
| 7E.1 | Controlled PPO stabilization | Complete, awaiting review |
| 7E.2 | Reference regularization and critic isolation | Complete, awaiting review |
| 7E.3 | [Scratch PPO and fixed curriculum](phase7e3.md) | Complete, awaiting review |
| 7F | [Full pretrained PPO comparison](phase7f.md) | Complete, awaiting review |
| 7G | [Independent frozen evaluation](phase7g.md), v1.1 consumed | Complete, awaiting review |
| 7H.1 | [Neural-guided search](phase7h1.md), frozen actors, classical MRV and bounded v1.0 validation smoke check | Complete, awaiting review |
| 7H.2 | [Full search benchmark and deployment selection](phase7h2.md), v1.2_search consumed | Complete, awaiting review |
| 8A | [Regional Queens for local human play](phase8a.md), FastAPI, React and the [DOM contract](browser-contract.md) | Complete, awaiting review |
| 8B | [Playwright automation on our local puzzle UI](phase8b.md) | Complete |
| 8C | [Live and search-guided trained browser policies](phase8c.md) | Complete |
| 8D | [Interactive AI Lab, neural decisions and search playback](phase8d.md) | Complete, awaiting owner review |
| 8E | [Reliability, integration verification and product hardening](phase8e.md) | Complete, awaiting owner review |
| 9A | [Screenshot dataset, single-board localization and grid geometry](phase9a.md) | Complete, awaiting owner review |
| 9B | [Pixel-only region and symbol recognition, engine validation and frozen evaluation](phase9b.md) | Complete, awaiting owner review |
| 9C | [Screenshot-to-solution pipeline, CLI, and local API](phase9c.md) | Complete, awaiting owner review |
| 10A | [Autonomous Chrome agent for local Play](phase10a.md) | Complete, awaiting owner review |
| 10B | [Chrome agent readiness, cancellation, recovery and native verification](phase10b.md) | Complete, awaiting owner review |
| 10C | [Offline neural inference in a Chrome extension worker](phase10c.md) | Complete, awaiting owner review |
| 10D | [Pixel-only Play screenshot recognition through offline ONNX prediction](phase10d.md) | Complete, awaiting owner review |
| 10E | [Browser-native solving, search and verified replay](phase10e.md) | Complete, awaiting owner review |
| 10F | [Browser-native autonomous Chrome agent](phase10f.md) | Implemented, awaiting owner review |
| 10G | [Local release packaging, installation and demonstration](phase10g.md) | Local candidate, awaiting owner review |
| 11A | [Repository presentation and release audit](release-readiness.md) | Prepared for owner review |
| 11B | [Open-core strategy](open-core-strategy.md), [licensing and publication audit](license-audit.md) and [model distribution review](model-distribution.md) | Prepared for owner review |

The FastAPI game and research APIs are implemented. A separate Next.js dashboard remains optional future work. The Chrome candidate is private.

Only move to a new phase after reviewing the prior phase. Never use external sites for browser automation; keep it within the project's own local puzzle environment.
