# Phase 7E.3 | Scratch PPO and fixed curriculum

Both conditions train the 310,210-parameter actor-critic from random
initialization on v1.0 training geometry. The paired runs share initial tensors
and evaluation predictions within seeds 42, 43 and 44. The existing observable
10-plane encoder, legal mask, sparse rewards, GAE and clipped PPO supply the
learning signals. Both actor and critic update the shared trunk.

| Condition | Exposure order |
| --- | --- |
| RL-S1 | Twelve independently shuffled blocks with one cycle at every size |
| RL-S2 | Twelve consecutive cycles at each size, starting at 4×4 and ending at 8×8 |

Every rollout collects 32 × 64 real transitions at one size. Each run collects
24,576 transitions per size and 122,880 overall. CPU environments and inference
use one live bucket per size. Returning to a bucket preserves its boards and
episode counters. The trainer synchronizes its replica before collection and
scores successor values under the same policy version as the rollout. A live
board can span updates, while each rollout retains its own behavior policy.
Each slot draws puzzles from a stream keyed by training seed, size and slot.
Actions and minibatch shuffling have separate generators. Episode lengths can
differ across policies and shift when each stream advances.

CUDA updates use FP32 Adam at 0.0003 with 4 PPO epochs, minibatches of 128, gamma
1, GAE lambda 0.95, clip epsilon 0.2, value coefficient 0.5, entropy coefficient
0.01 and max gradient norm 0.5. The existing post-step behavior KL stop at
0.02 can shorten any rollout's optimization. The remaining rollout schedule
still runs. Both conditions use zero reference regularization and zero
preliminary critic fitting.

## Reproduction and recovery

Run these commands from the repository root with the v1.0 development data and CUDA available.

```powershell
.\.venv\Scripts\python.exe -u scripts/train_scratch_ppo.py
.\.venv\Scripts\python.exe scripts/train_scratch_ppo.py --report-only
```

The first command freezes the protocol and runs the six cells sequentially under
`experiments/phase7e3/<condition>/<seed>/`. The second rebuilds the local HTML
and JSON comparison from saved data. Its first verification of each final
checkpoint replays the 500 greedy development episodes on CPU and stores a
receipt tied to the checkpoint hash. Subsequent reports reuse matching receipts.
The random and frozen V2-D reference results come from the existing Phase 6B and
7B validation records.

Run artifacts include initial identity, per-cycle history, puzzle-level validation,
cycle checkpoints, best and final checkpoints, and a training summary. The best
checkpoint is the earliest measured cycle with the most greedy solves, including
cycle zero. The cycle-zero file contains the initial model in actor-critic
format. Cycle 12 onward also captures Adam and RNG state in the existing PPO
format. Recovery continues from the most recent published 12-cycle boundary.
It restores optimizer and action/shuffle streams, then resets all environment
buckets with new per-size streams derived from that boundary. Work after the
last checkpoint is replayed and artificial resets contribute zero transitions.
Completed runs are reused.

## Evaluation and analysis

The six fixed budgets cover cycles 0, 12, 24, 36, 48 and 60. Each greedy check
visits all 500 development validation puzzles. Cycles 0 and 60 also use stochastic
seeds 701–703 on all 500 puzzles. Difficulty slices use zero singleton regions
and the training-puzzle 90th percentile of solver nodes using the higher
quantile. Those scalar metadata enter reporting only.

The primary result is final overall greedy solves at 122,880 transitions. The
paired effect is curriculum minus mixed. Each of 10,000 percentile-bootstrap
draws resamples puzzles within size and carries all matched training and
evaluation outcomes for a puzzle together. Training-seed sample SD is separate
from the conditional puzzle interval. Sample efficiency uses the trapezoidal
average of the six equally spaced greedy validation rates. The before-stage,
stage-end and final metrics use the same budgets for the mixed condition.
Before-stage changes for curriculum describe transfer ahead of direct exposure.

Training sparsity uses positive rewards per transition, solves per completed
episode and the fraction of rollout cycles without a solve. The first-success
record orders each cycle's real transitions by vector tick and then slot. The
row-major actions may span multiple PPO updates. The report reconstructs the
training puzzle from the slot's puzzle stream and verifies the recorded path
with the engine. Independent critic diagnostics
pair predictions with actual terminal returns from fixed-policy stochastic
validation trajectories. Each decision contributes one prediction. With gamma
one and sparse rewards, its return is the observed terminal reward. The
empirical mean of those same returns is the constant baseline. Explained
variance is undefined when all targets in a group are identical.

## Results

All six runs completed without recovery. Each row uses 122,880 real transitions,
with 24,576 per size. Matched starting tensor and prediction fingerprints agreed
for all three seeds. The final checkpoints reproduced all 3,000 greedy
validation outcomes.

| Condition | Seed | Initial → final greedy, out of 500 | Initial → final stochastic, out of 1,500 | Adam steps |
| --- | ---: | ---: | ---: | ---: |
| RL-S1 | 42 | 10 → 35 | 19 → 81 | 245 |
| RL-S1 | 43 | 9 → 46 | 23 → 119 | 330 |
| RL-S1 | 44 | 7 → 31 | 22 → 96 | 274 |
| RL-S2 | 42 | 10 → 13 | 19 → 44 | 177 |
| RL-S2 | 43 | 9 → 24 | 23 → 56 | 223 |
| RL-S2 | 44 | 7 → 14 | 22 → 46 | 208 |

Mean final greedy rates were 7.47% for mixed and 3.40% for curriculum. The paired
effect was −4.07 percentage points, with a 95% puzzle interval of −5.47 to
−2.67 points and a paired seed SD of 0.58 points. The macro effect was −9.29
points [−11.64, −7.01], the sampled effect was −3.33 points [−4.31, −2.36], and
the budget-curve average effect was −1.78 points [−2.46, −1.10]. The intervals
describe puzzle uncertainty conditional on these training seeds. The existing
uniform-legal sampled validation reference was 1.31%. Frozen supervised V2-D
solved 72.00% greedily and provides context for a different training method
and data budget.

| Board size | Mixed final greedy | Curriculum final greedy | Curriculum stage-end greedy | Curriculum change before direct exposure |
| --- | ---: | ---: | ---: | ---: |
| 4×4 | 49.17% | 9.17% | 39.17% | 0.00 pp |
| 5×5 | 15.56% | 8.89% | 12.78% | +2.22 pp |
| 6×6 | 4.67% | 6.00% | 3.67% | +2.67 pp |
| 7×7 | 0.89% | 1.33% | 0.67% | 0.00 pp |
| 8×8 | 1.56% | 0.00% | 0.00% | 0.00 pp |

At 4×4 the curriculum lost 30.00 points from its stage end. Mixed training
gained 3.33 points at the same pair of budgets. Transfer before direct exposure
was small on 5×5 and 6×6. The paired final intervals for 6×6 and 7×7 both
included zero. Development validation recorded zero invalid actions.

Every run found a training success at each size. Positive reward frequency
ranged from 11.38% on 4×4 to 0.047% on 8×8 for mixed, and from 12.30% to 0.079%
for curriculum. At 8×8, 15 of 36 mixed rollouts and 7 of 36 curriculum rollouts
had no success. Every 4×4, 5×5 and 6×6 rollout recorded at least one success.
Mean 4×4 behavior entropy fell from 1.194 to 0.219 nats for mixed and from
1.235 to 0.173 nats for curriculum. Each of the 360 updates hit the KL stop,
and the logged optimization still completed 1,457 Adam steps.

The final independent critic MSE averaged 0.558 for mixed and 0.253 for
curriculum, compared with empirical constant-mean MSEs of 0.362 and 0.231
respectively. These averages weight the 15 seed-by-size groups equally in
each condition. Defined explained variance ranged from −0.062 to +0.036.
Two 8×8 seed groups had constant returns and undefined explained variance.
The low error at large sizes often coincided with near-constant negative
returns, and the critic captured little state-dependent return variation.

Execution took 1,573.3 seconds through training and validation, including
816.2 seconds in rollout collection and 122.8 seconds in PPO optimization.
Peak RTX A500 CUDA memory was 118.88 MiB allocated and 154.00 MiB reserved.
The [local report](../experiments/phase7e3/scratch_ppo_comparison.html)
contains every seed, stage, first successful trajectory and interval.
