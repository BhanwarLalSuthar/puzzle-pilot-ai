# Phase 7G | Independent frozen evaluation

**v1.1 is consumed.** Preserve the archive and keep these layouts, labels and failures
out of training, selection and tuning. The earlier test shards stayed closed.
Use train and validation for development and a new independent set for future final claims.

## Decision

Keep supervised V2-D as the greedy deployment reference. RL-P2 seed 42 cycle 60
remains the predetermined RL candidate. The primary difference was −2.40 percentage
points (paired 95% CI −5.40 to +0.60). Neither greedy policy established superiority.
Both solved 349, V2-D alone solved 35, P2 alone solved 23, and both failed 93.

| Policy | Greedy / 500 | Sampled solves / trials | Sampled rate |
|---|---:|---:|---:|
| V2-D | 384 (76.8%) | 5,426 / 10,000 | 54.26% |
| RL-P2 | 372 (74.4%) | 6,080 / 10,000 | 60.80% |
| RL-P1 | 371 (74.2%) | 6,028 / 10,000 | 60.28% |
| Mixed scratch RL-S1 | 37 (7.4%) | 694 / 10,000 | 6.94% |
| Forced first | — | 27,403 / 50,000 | 54.81% |
| Singleton first | — | 4,687 / 50,000 | 9.37% |
| Uniform legal | — | 579 / 50,000 | 1.16% |

P2 had the highest observed weighted sampled rate. Its secondary gain over
V2-D was +6.54 points (95% CI +5.46 to +7.63). P1 was close and led narrowly
on equal-size sampled macro rate (69.34% vs 69.23%). The study cannot establish
that P2 beats P1 or that retraining would reproduce the gain. Conditional Monte
Carlo standard errors were 0.39 and 0.41 points for P2 and V2-D respectively.

On sizes 7 and 8 combined, P2 solved 196/300 vs 207/300 greedily
(−3.67 points, −8.01 to +1.00) and 2,881/6,000 vs 2,439/6,000 sampled
(+7.37 points, +5.85 to +8.93). On zero singleton, at most one singleton,
and high cost boards P2 solved 40/52, 118/157 and 21/39 greedily vs
43/52, 125/157 and 21/39. These overlapping slices are exploratory.

P2 assigned 94.12% mean correct mass vs 92.14% on 3,310 sampled solution
states. It included a correct action in its top three on 3,304 states.
In 128 autonomous failures its first mistake came after 2.20 placements on
average. The best correct alternative averaged rank 2.32, and a forced move
was available 75% of the time. This supports testing policy-guided search
on development boards. Search performance remains unmeasured.

## Controls and interpretation

The [generation contract](../configs/datasets/v1.1_rl_benchmark.json) and
local `experiments/phase7g/evaluation_protocol.json` fix the quotas, seeds,
checkpoint digests and endpoints. The initial preflight encountered a NumPy
integer serialization error before generation. Its two inventory files remain
in `experiments/phase7g_preflight`. After conversion to native counts,
validation reproduced 359 and 360 solves for P2 and V2-D. The portable actor
matched logits exactly on 20 validation boards on both devices. Probabilities
and greedy choices also passed. The original freeze source is archived as
`frozen_source.txt`.

Generation took 21.59 seconds. The 500 unique, connected, solver-verified
boards exclude 5,500 prior canonical identities across both inventories.
Phase 7 used development layouts from those datasets. Largest remainders
with lexical ties allocate integer quotas. The manifest binds geometry,
separate audit data and the protocol. Only geometry entered autonomous
play. Every legal placement consumes a row, so a terminal length of N means
solved. Archived actions are replayed through the engine before analysis.
No training, optimizer construction for updates, search or reselection occurred.

FP32 CPU inference used two threads and one homogeneous size per rollout
batch. Trials used independent puzzle streams matched across policies.
The owner specified 20 neural trials in place of the configuration's 100.
All three heuristics used 100, with first row-major preferred action and
uniform fallback. Sampled rollout counts are episode denominators.
Bootstrap units are canonical puzzles. Average within puzzle before paired
size-stratified resampling (10,000 draws, percentile 95%, seed 714311).
Wilson intervals apply to greedy rates. MC SE uses the sum of within-puzzle
sample variances divided by trial count and squared puzzle count under the
square root. Secondary and subgroup intervals have no multiplicity correction.

The fixed-state diagnostic shuffles each verified solution with
`derive_seed(714307, "states", fingerprint)` and scores each nonterminal
prefix. First-error depths are zero-based. Forced means a sole legal cell
in some row, column or region. Singleton means a legal area-one region.
High cost uses at least 55 nodes (training 90th percentile).

## Local reproduction and deployment

Historical order in PowerShell from the repository root with the existing venv
and `$env:PYTHONPATH='src'` follows. The first three commands are one-time
steps. Do not repeat them on the consumed benchmark.

```powershell
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent_pool
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent_play
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent_analysis
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent_resources
.venv\Scripts\python.exe -m puzzle_pilot.evaluation.independent_report
```

Analysis and reporting alone rebuild results from saved observations and
measurements. Open [the offline report](../experiments/phase7g/final_rl_evaluation.html).
The initial freeze through report took 297.84 seconds including orchestration.
The seven rollout loops took 141.53 seconds combined. Integrity checks compare
historical file hashes excluding closed test shards, and before/after model
tensor digests. See `execution.json` and `integrity.json`.

The inference-v1 export uses `model_config.json` and `feature_schema.json`
alongside the model card, weights and checksums in `artifacts/puzzlepilot_rl_p2`.
Each actor has 301,889 parameters vs 310,210 for the full actor-critic.
Use CPU for interactive single-board inference. Median P2 8×8 episode time
was 6.90 ms CPU vs 16.58 ms CUDA. For 128 boards median forward time was
25.71 ms CPU vs 3.16 ms CUDA. Episode timings repeat one development puzzle
per size and should not be interpreted as population estimates. The 54 cases
use five warmups, 30 synchronized repeats and report peaks for forward and
end-to-end decisions. Peak CUDA allocation was 23.10 MiB.
