# Phase 7E.1 · Controlled PPO stabilization

The supervised policy already solves 86 of the 100 validation boards at 6×6. A critic
can reduce its average error by learning the mean reward while still giving poor
state-specific guidance. Updating its shared features can also change the actor's
ranking of nearly tied moves. This study separates two possible mitigations.

| Arm | Backbone and actor head | Critic head | Preliminary fitting |
| --- | ---: | ---: | --- |
| PPO-A | 3e-5 | 3e-5 | None |
| PPO-B | 1e-5 | 3e-5 | None |
| PPO-C | 3e-5 | 3e-5 | Four passes with the actor frozen |

Every run starts from the pinned Phase 7C weights. The driver writes the complete
protocol before sampling. It uses the Phase 7D GAE, sparse rewards and loss with
three disjoint Adam groups and one joint gradient clip. Each joint cycle collects
32 × 64 new transitions. The 0.02 post-step minibatch KL rule can shorten the
four optimization epochs. Ten cycles fix the interaction budget at 20,480 per
run, so a smaller policy rate can allow more gradient steps.

For each seed, a separate collector supplies 2,048 preliminary transitions
shared by all three arms. Another 2,048 training transitions measure generalization
to an independent draw from the same training distribution. Layouts can overlap.
Both use fixed detached GAE returns from the initial model. PPO-C fits only the
critic head with a separate Adam and verifies exact logits, probabilities and
greedy actions on the fitting states. All arms then start joint optimization
with empty Adam state and new environments. Only train geometry enters PPO.

The training seed drives action sampling. Offsets 1,000 and 2,000 select environment
and shuffle streams. Preliminary, diagnostic and warm-up streams use offsets
3,000 through 7,000 as recorded in the protocol. The per-slot layout streams match
initially. Policies can finish episodes at different times, so later states and
actions can diverge. These offsets also distinguish PPO-A from the Phase 7D seed-42
diagnostic.


## Reproduction and recovery

From the repository root with CUDA available, run the following commands.

```powershell
.\.venv\Scripts\python.exe scripts/stabilize_ppo.py
.\.venv\Scripts\python.exe scripts/stabilize_ppo.py --report-only
```

The first command runs missing experiments sequentially under
`experiments/phase7e1/<arm>/<seed>/`. It requires the v1.0 development dataset
and `experiments/phase7c/pretrained_actor_untrained_critic.pt`. It skips completed
runs. The second command regenerates the standalone HTML, comparison JSON and
summary CSV from the saved histories without training. Keep the original output
directory intact and use a separate workspace for a new replication.

The initial checkpoint captures the joint starting point after any warm-up.
History embeds validation outcomes and the optimizer measurements for each cycle.
Each completed update publishes a Phase 7D checkpoint after its history is saved.
Rerunning the first command restores the last published cycle and discards any
unpublished history tail. Before the first committed cycle it restarts from source.
Resume restores Adam and sampling state but resets all live environments. The
history records the recovery boundary and the summary flags resumed runs because
they can differ from uninterrupted runs.

## Reading the results

Cycle zero measures validation before joint PPO. Each evaluation uses fresh CPU
environments. Stochastic validation uses seeds 701, 702 and 703, with 100 episodes
each. A solve gives +1 and a dead end gives −1, so average return equals twice
the solve fraction minus one. Both endpoints also cover all 500 validation puzzles
greedily, weighted by puzzle count. No test labels enter the study.

Critic MSE and explained variance at cycle zero use the independent diagnostic
rollout. Subsequent training diagnostics rescore the current behavior rollout
after optimization. The targets and visited states can change across cycles.
Gradient norms are pre-clip minibatch measurements. Exact behavior KL measures
change within a cycle. Cumulative forward KL and greedy agreement use the same
586 legal decision states along V2-D greedy validation trajectories, weighting
each decision equally.

The primary comparison is the mean final greedy rate on 6×6 over seeds 42–44.
A mean below 84% triggers the engineering screen. Sample SD describes training
seed variation. The 95% paired percentile intervals resample puzzle IDs 10,000
times with seed 7101, keeping all training and evaluation seeds together. They
describe puzzle uncertainty conditional on these seeds and have no multiplicity
adjustment. The screening rule is separate from significance testing.

## Recorded results

All nine runs completed without resume. The table reports percentages and sample
SD in percentage points. The final column uses greedy evaluation across all sizes.

| Policy | Greedy 6×6 | Sampled 6×6 | Worst greedy | Greedy cycles 8–10 | All 500 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2-D | 86.00 | 60.67 | — | — | 72.00 |
| PPO-A | 78.00 ± 1.00 | 66.56 ± 3.56 | 77 | 77.67 | 69.13 |
| PPO-B | 83.67 ± 1.53 | 65.00 ± 0.88 | 82 | 82.78 | 72.87 |
| PPO-C | 77.67 ± 1.53 | 62.44 ± 1.68 | 76 | 77.78 | 66.53 |

All three triggered the regression screen. PPO-B reduced mean cumulative KL from
0.0850 for A to 0.0380 nats and gained 5.67 greedy points over A (paired 95%
interval +1.67 to +10.00). Its difference from V2-D was −2.33 points (−6.67 to
+1.67). Its aggregate gain across sizes accompanied an 8×8 increase from 53.33%
to 59.78% and a 5×5 decline from 91.67% to 86.67%. It used every available joint
step, while A averaged 442 of 640.

Warm-up reduced independent mean MSE from 0.7580 to 0.6093 with exact actor
preservation. After joint training, C differed from A by −0.33 greedy points
(−4.67 to +4.00). Better initial value fitting provided no clear protection.
Retain V2-D. PPO-B is the strongest starting comparison for another bounded
study if authorized. These observations do not justify full-scale training.

