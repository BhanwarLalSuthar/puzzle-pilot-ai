# Phase 7F | Full pretrained PPO

## Reproduction

From the repository root, run these commands in order with the existing CUDA environment.

```powershell
.\.venv\Scripts\python.exe -u scripts/train_pretrained_ppo.py
.\.venv\Scripts\python.exe scripts/report_pretrained_ppo.py
```

The first command freezes the protocol and environment under
`experiments/phase7f/` before running the six jobs sequentially. It reuses the
Phase 7E.3 runner, schedule streams and five live size buckets. Each seed
42 through 44 gets twelve shuffled blocks of sizes 4 through 8, matched
between conditions. A cycle collects 32 x 64 new CPU transitions from
v1.0 train geometry. One behavior fingerprint owns that rollout. Completed
slots reset, live slots wait for their next size cycle. No reward changes,
expert labels or search enter training.

Both arms start from the pinned Phase 7C checkpoint, including the same
untrained critic. Checks cover file SHA-256, actor equality, disjoint
storage, probe predictions, parameter group hashes, fresh Adam and
360/500 greedy parity before optimization. Both cache V2-D logits for
diagnostics. Only P2 adds 0.1 times KL(current || V2-D) to its objective
and detaches value-head inputs. P1 shares critic gradients and uses zero
penalty. This comparison changes two settings together.

FP32 CUDA Adam uses 1e-5 for backbone and actor head, 3e-5 for the critic
and epsilon 1e-5. No warm-up. Gamma is 1, GAE lambda 0.95, clipping 0.2,
full MSE weight 0.5, entropy bonus 0.01 and global gradient norm cap 0.5.
Each rollout permits four epochs of sixteen 128-row minibatches.

## KL audit

The PPO tests and training histories supported keeping the existing rule.
Preparation checks masks against the observable legal plane, verifies the
chosen action, and retains fixed old log probabilities, values and GAE
targets. Synchronization checks model versions and recomputes scores before
optimization. Across the 360 scratch cycles the maximum initial absolute
log probability discrepancy was 9.54e-6. Initial ratios were within
approximately 1e-5 of one. Norms are recorded before global clipping and
each counted minibatch performs one Adam step.

For log ratio d = log current minus log behavior, the behavior expectation
of expm1(d) - d equals KL(behavior || current) since the ratio has expectation
one on the common legal support. After each step the same minibatch is
rescored. A mean strictly above 0.02 ends optimization for this rollout.
That sample is adaptive and noisy. The full categorical diagnostic instead
averages all legal-action KLs over 2,048 rollout states. Equal minibatch
means in history describe the optimization path. They do not determine
stopping. The old logs retained means but omitted individual triggering
values. Phase 7F records the last check and verifies all earlier checks.

Scratch used 3e-4 throughout, 30 times the pretrained policy rate. All
360 scratch cycles stopped after 1 to 20 steps (1,457 total). In 277 the
full-rollout exact KL also exceeded 0.02. Rapid policy movement and the
local stopping rule explain how every cycle could stop even though 83
ended below or at the threshold on the full diagnostic. These records
cannot isolate the effect of learning rate from initialization.

## Validation and recovery

At cycles 0 through 60 in steps of ten, each arm plays the same 500 greedy
validation episodes. Endpoint sampling uses seeds 701 to 703. The report
command scores the saved checkpoints offline on all 6,000 validation
states and checks legacy greedy validation at endpoints. It checks
development file hashes separately from the protected file size and
timestamp audit. Only train and validation shards are hashed. The shared
inventory supplies split-filtered geometry. Test labels stay closed.

The report retains state counts for mixed choices, no forced move, board
singleton counts, larger sizes and high cost (training 90th percentile
with the higher quantile). Completion slices use puzzle attributes.
Agreement and KL(V2-D || current) use fixed states. Relative L2 change
divides the difference norm by the initial group norm. Separate seeds
801 to 803 supply diagnostic trajectories. Each pre-action value receives
its completed return at gamma one. Bias uses prediction minus outcome.
The empirical constant fits these observations. The independent baseline
uses mean terminal reward across training episodes through cycle 60
(first rollout for cycle zero). Zero target variance leaves EV undefined.

Cycle zero stores model weights. Each ten-cycle boundary thereafter
includes Adam, RNG streams and counters. Resume resets every size bucket,
replaying unpublished cycles with fresh environment streams. The earliest
highest greedy count including cycle zero defines exploratory best.pt.
The candidate uses only the highest final mean greedy condition, then
higher stochastic completion, then lower fixed-state drift, with P1
as the deterministic fallback. Seed 42 always represents that condition.

The primary difference is P2 minus V2-D. Secondary comparisons cover P1
minus V2-D, P2 minus P1 and both arms minus scratch mixed. Paired
percentile intervals use 10,000 within-size puzzle resamples (7101),
retaining all training and sampling seeds together. They describe
conditional puzzle uncertainty. Sample SD describes training seed spread.
There is no multiple comparison adjustment. Validation was reused during
development. An independent benchmark is still required.


## Measured development results

Each row uses 500 greedy and 1,500 sampled episodes. V2-D solved 360
and 800 respectively. The six jobs ran sequentially in 4,094 seconds on
the RTX A500 Laptop GPU. Peak PyTorch allocation was 120.9 MiB and peak
reservation was 156 MiB. Offline diagnostics are separate.

| Arm | Seed | Greedy | Sampled | Legacy /50 | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 42 | 360 | 876 | 44 | 3840 | 493 |
| P1 | 43 | 354 | 898 | 43 | 3840 | 596 |
| P1 | 44 | 354 | 901 | 42 | 3836 | 734 |
| P2 | 42 | 359 | 922 | 44 | 3840 | 756 |
| P2 | 43 | 367 | 905 | 45 | 3840 | 795 |
| P2 | 44 | 369 | 902 | 44 | 3840 | 716 |

359 cycles ran all 64 steps. One P1 cycle stopped after 60 steps.
P1 averaged 71.20% greedy (seed SD 0.69 points) and 59.44% sampled
(SD 0.91). P2 averaged 73.00% (SD 1.06) and 60.64% (SD 0.72).
All 3,000 final greedy trajectories matched checkpoint replays.

| Greedy contrast | Points | Paired 95% interval | Wins / losses / ties across seed-puzzle pairs |
|---|---:|---:|---:|
| P2 minus V2-D | +1.00 | -1.87 to +3.80 | 118 / 103 / 1279 |
| P1 minus V2-D | -0.80 | -3.87 to +2.27 | 132 / 144 / 1224 |
| P2 minus P1 | +1.80 | -0.20 to +3.87 | 129 / 102 / 1269 |
| P1 minus mixed scratch | +63.73 | +60.27 to +66.93 | 962 / 6 / 532 |
| P2 minus mixed scratch | +65.53 | +62.13 to +68.87 | 990 / 7 / 503 |

| Greedy % | 4 (40) | 5 (60) | 6 (100) | 7 (150) | 8 (150) | Macro |
|---|---:|---:|---:|---:|---:|---:|
| V2-D | 92.50 | 91.67 | 86.00 | 68.00 | 53.33 | 78.30 |
| P1 | 94.17 | 86.11 | 79.67 | 66.67 | 58.00 | 76.92 |
| P2 | 99.17 | 86.67 | 83.00 | 69.11 | 57.78 | 79.14 |

Greedy superiority remains uncertain. Both arms lost ground on 5 and 6.
The stronger signal is sampled completion, up 6.11 points for P1
(3.82 to 8.42) and 7.31 for P2 (5.07 to 9.60). Fixed-state top-1 fell
from 98.50% to 97.62% and 98.31%, while correct mass rose from 92.75%
to 94.71% and 94.42%. P2 retained more greedy actions (69.24% vs
60.86%) and had lower reference KL (0.0464 vs 0.1218 nats).

P1 and P2 critic MSE averaged 1.003 and 1.047. Both beat training
constants (1.072 and 1.111) but exceeded empirical constant errors
(0.943 and 0.958). Positive biases of 0.255 and 0.297 offset the modest
explained variance of 0.046 and 0.021. Isolation did not yield a stronger
critic in this comparison.

The [local dashboard](../experiments/phase7f/pretrained_ppo_comparison.html)
includes decision replays. See summary.json for all strata, denominators
and intervals, summary.csv for checkpoint rows and candidate.json for the
selected model hash. The selected P2 seed 42 itself solved one fewer
puzzle than V2-D. Phase 7G should first freeze both model hashes and a
paired greedy primary endpoint, then use a new canonically disjoint
benchmark once after approval. Record decisions before scoring and keep
fixed-seed sampling secondary. Do not tune on those outcomes.
