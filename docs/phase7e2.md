# Phase 7E.2 | Reference regularization and critic isolation

A behavior policy changes every cycle. Its KL stop can limit one update while
allowing cumulative drift from the supervised actor. D adds a persistent anchor.
E tests whether the value loss changes features used to rank moves. F combines
both changes. B keeps the [Phase 7E.1 settings](phase7e1.md).

| Arm | KL coefficient | Critic gradient enters trunk |
| --- | ---: | --- |
| B | 0 | Yes |
| D | 0.1 | Yes |
| E | 0 | No |
| F | 0.1 | No |

The trainable actor and fresh critic come from Phase 7C. A separate frozen V2-D
actor scores observable rollout features once. The same permutation indexes its
logits, original legal masks and PPO samples. Masked log probabilities are zeroed
at illegal cells before computing KL(current || V2-D) in double precision.
The penalty adds its coefficient times mean KL to the existing objective.
The approximate KL(behavior || current) stop stays at 0.02. Fixed-path comparisons
use 586 V2-D validation decisions in both directions. Historical drift means
KL(V2-D || current). All KL values use nats.

Isolation detaches only the value head input. Actor gradients still reach the
trunk, and the value head can still learn. The shared global norm clip means
large head gradients can still affect the size of an actor step.


## Protocol and reproduction

The first command freezes the protocol under `experiments/phase7e2/`, checks
the archived B runs and copies them with SHA-256 receipts. The second runs
missing cells sequentially on CUDA. The third scores saved checkpoints and
builds the report. The last regenerates it from saved observations alone.

```powershell
.\.venv\Scripts\python.exe scripts/preserve_ppo.py --audit-only
.\.venv\Scripts\python.exe scripts/preserve_ppo.py
.\.venv\Scripts\python.exe scripts/preserve_ppo.py --diagnose
.\.venv\Scripts\python.exe scripts/preserve_ppo.py --report-only
```

Each seed (42, 43, 44) shares the two 2,048-transition preliminary streams
and initial PPO rollout with its control. The policy uses 1e-5 for trunk and
actor head, 3e-5 for critic, no warm-up and ten fresh 32 by 64 training
rollouts. All other optimizer, reward and RNG settings follow B. Ordinary
cycles preserve live episodes. Recovery restores Adam and RNGs but resets
environments. One D/42 setup attempt stopped before joint collection because
the cycle-zero diagnostic lacked reference logits. Its separate initialization
was excluded. The corrected run started fresh.

Each cycle evaluates 100 validation puzzles at 6x6 greedily and with seeds
701-703. Both endpoints also cover all 500 validation puzzles greedily.
Independent seeds 801-803 provide completed stochastic returns at the two
endpoints. Each decision receives the terminal reward because gamma is one
and intermediate rewards are zero. These validation trajectories never enter
optimization. CSV fields `mse` and `ev` describe rollout GAE targets. Fields
starting with `mc_` describe completed returns.

The primary screen flags mean final greedy below 84%. The overall floor is
70%. Also require improved sampled return over V2-D. Paired 95% percentile
intervals use 10,000 draws with seed 7101 and keep all seeds for each puzzle.
They describe development puzzle uncertainty conditional on these seeds.
Training-seed variation uses sample SD. No multiplicity adjustment applies.


## Results

All 12 runs completed without resume, using all 640 optimizer steps each.
The nine new runs used 184,320 joint transitions, 399.49 seconds for collection
and updates including synchronization, and 595.57 summed run seconds including
validation. Peak allocated CUDA memory was 107.05 MiB on the RTX A500.
V2-D scored 86% greedy, 60.67% sampled and 72% overall.

| Arm | Greedy % (SD) | Sampled % (SD) | Return | Overall % (SD) | Historical drift | Agreement % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 83.67 (1.53) | 65.00 (0.88) | .300 | 72.87 (.81) | .03796 | 71.90 |
| D | 82.67 (.58) | 64.67 (1.67) | .293 | 70.87 (.70) | .02271 | 77.99 |
| E | 80.00 (1.73) | 65.11 (1.71) | .302 | 70.73 (.42) | .03635 | 71.79 |
| F | 84.00 (1.00) | 65.78 (1.17) | .316 | 70.80 (1.22) | .02369 | 77.59 |

F alone cleared both floors. Its sampled improvement over V2-D was 5.11 points
[0.11, 10.11]. Greedy differences from B were -1.00 [-3.33, 1.33] for D,
-3.67 [-7.00, -0.67] for E and +0.33 [-2.33, 3.00] for F. The interaction
F - D - E + B was +5.00 [1.33, 9.00]. The combination recovered the losses
seen separately. Its advantage over B on greedy solves remains uncertain,
and overall performance fell 2.07 points [-3.53, -0.60] versus B. Recommend
F for PPO review and keep V2-D as the supervised reference.

Independent completed-return MSE fell from .9884 at initialization to .8462
for F. Its constant comparator scored .8204. Across arms, explained variance
was .0098 to .0169 and predictions averaged .170 to .229 above returns.
Bias increases MSE but cancels in explained variance. For F, MSE was .945
at depth zero and .185 at depth five, where all observed returns were +1.
About 44 of 100 identical starting boards per F run had both outcomes under
different sampling seeds. Stochastic variation is measurable. Three draws
cannot separate irreducible variance from missed state information. The
critic captured little variation beyond a constant on these trajectories.

See `ppo_preservation_report.html`, `comparison.json` and `summary.csv` in
the phase output directory for the complete per-seed and paired results.

