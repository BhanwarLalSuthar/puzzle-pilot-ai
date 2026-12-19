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

## Phase 2B

- Planting a solution first guarantees a witness. Growing a region by attaching an orthogonal neighbor preserves connectivity inductively. Counting completions then tells us whether the witness is unique.
- Rejection sampling can spend most of its time discarding structurally valid boards. Delaying some seed growth improved measured yield at sizes 6–8 by creating more singleton regions, which also changes what an eventual model would see.
- A canonical key removes superficial variation from a layout. A rotated puzzle can look different while preserving the exact constraint structure. Future splits should use this key across batches and also evaluate broader diversity.
- Benchmark search metrics on matched inputs and the same cutoff. A forced row decision under MRV measures one solver's search choices. Singleton counts and search counters alone do not establish difficulty for people or learned policies.

## Phase 3A

- Region IDs are names. Turning them into scalar pixel values would introduce arbitrary magnitudes. Four directional boundary planes preserve region geometry under any relabeling and give a convolutional model spatial inputs.
- Legal actions and supervised correct actions answer different questions. After action 1 on the 4×4 fixture, action 10 is legal, but only 7, 8, and 14 extend the unique solution. Each of those three receives probability one third.
- A unique solution has one fixed set of queen cells. Its subsets capture different orders without duplicating a placement state. Sampling by depth gives early and late positions more even coverage than sampling uniformly over all subset ranks.
- The canonical puzzle ID groups puzzle variants for a future split. The oriented layout and placed action IDs identify a sample's actual observation and keep action coordinates aligned.
- A policy trained only on solution-consistent states sees no examples of undoing an incorrect decision. Any future recovery task needs states and actions that expose that behavior.

## Phase 3B

- Splitting by puzzle before sampling keeps different partial placements of the same solution out of other splits. The canonical fingerprint applies this rule across rotated, mirrored, and relabeled layouts.
- File hashes detect changed bytes. The semantic fingerprint compares content across builds even when timestamps or archive bytes change. Deep verification can detect a wrong target that still looks numerically valid and has fresh checksums.
- A uniformly random legal move is often correct near the end of a solution. Aggregate correctness can hide this depth effect, so report the baseline by size, depth, and split.
- The pilot shows a shift toward singleton regions at larger sizes, where seed expansion is delayed. Compare growth modes within a size and track the effect on region composition and legal choices before scaling.

## Phase 3C

- A map-style dataset answers one indexed sample request. A batch sampler picks which indices go together. Grouping by spatial size avoids padding and creates a well-defined tensor shape for each batch.
- Timing the first batch measures worker startup and cold decompression as well as loading. Timing warmed epochs isolates recurring costs. On this Windows pilot, zero workers gave faster startup and higher steady throughput at batch size 32.
- A policy can be accurate on clean partial states while failing most complete puzzles. One legal but incorrect choice can prevent completion. Keep one-step correctness and engine-measured solve rate as separate outcomes.
- Singleton cells and sole candidates expose useful structural information. Measure performance on examples where these shortcuts are absent and preserve the held-out test set for final evaluation.

## Phase 4

- A convolution learns a local pattern and applies it at every grid position. A 1×1 head can score each cell without fixing the number of output actions at construction.
- A residual block learns a correction to its input. GroupNorm normalizes within an example, which is useful for the same model on both full batches and single boards.
- Logits are raw scores. Legal masking and softmax turn them into probabilities on the permitted actions. A terminal board has no such distribution, so its probability row is zero and its action is the no-move sentinel.
- Backward computes gradients of a scalar with respect to parameters. The diagnostic checks connectivity while keeping the random weights intact. One-step action accuracy on existing partial states can be much higher than the rate of completing a puzzle from scratch.

## Phase 5A

- Soft targets reward assigning probability to every valid next action. If there are several correct moves, even a matching prediction has positive cross-entropy. KL measures the gap above that target entropy.
- Correct probability mass and greedy accuracy can improve while cross-entropy rises. Look at how probability is distributed among all of the correct actions before interpreting the loss.
- AdamW maintains moment estimates for each parameter. Loading only model weights would discard this history. The checkpoint continuation compares both predictions and the next update.
- Memorizing 32 fixed states verifies supervision and update plumbing. Generalization needs held-out puzzles and full-puzzle rollouts.

## Phase 5B

- A mini-batch contributes one optimizer update. An epoch advances through all 4,800 training states in 150 mini-batches. When the final batch for a board size is smaller, averaging per-sample totals preserves its actual weight in the metrics.
- A plateau scheduler gives AdamW a smaller step size when validation KL stalls. Early stopping gives the run a finite budget for finding a new meaningful improvement. The actual minimum KL can still qualify for a checkpoint when the drop is smaller than either patience threshold.
- On this pilot, validation top-1 rose from 98.17% at epoch 2 to 99.17% at epoch 12 while validation KL rose from 0.274026 to 0.619846. Training KL dropped from 0.236983 to 0.000610. The model fit the training targets more closely while its validation probabilities moved farther from the soft targets.
- A solve starts on an empty board and depends on every greedy placement. A model with 98.17% action accuracy on sampled validation states solved 37 of 50 full puzzles. Validation contains just ten puzzles per size and 23 states without a forced move, so a few outcomes move those estimates substantially.

## Phase 5C

- Choose the checkpoint, comparison, and evaluation settings before opening test results. The v0.1 test labels have been used for the epoch-2 result. Use development splits for future iterations and a new untouched benchmark for the next final evaluation.
- The same puzzle contributes related states and, for randomized baselines, repeated outcomes. Resample puzzles within board size and keep the policies paired on each draw. The observed 1.54-point solve-rate difference versus forced-move-first had a paired 95% interval from −12.06 to +15.02 points.
- Test top-1 was 98.50% on sampled solution-consistent states and 94.62% on autonomous decisions through the first mistake. The autonomous sample follows the policy’s own choices. All 50 first moves were correct, and 14 puzzles still reached a dead end.
- Trace analysis can locate the first placement outside the verified solution and rank the alternatives using the recorded logits. An available forced move was ignored in 12 of 14 failures. That is an observable pattern in the pilot and a candidate for further study on development data.

## Phase 6A

- Changing the generator changes which shortcuts are available. At size 8, mean singleton regions fell from 4.08 in the pilot development data to 3.02 in v1.0. Most new puzzles are larger, so within-size comparisons help distinguish generator changes from size composition.
- Expert correction lets a fixed policy contribute states along its own decision path while keeping a valid placement-only target at each step. An expert action replaces an incorrect proposal before the board changes. One state can appear in both the stratified and policy traces and retain both sources.
- Intervention rates describe this particular frozen policy and the states it visited with expert assistance. The rate reached 29.25% with three queens placed. Use the new validation subsets to measure what a fine-tuned policy learns, and keep the reserved benchmark for a final comparison.

## Phase 6B

- A weight-only start transfers the learned policy while giving each run its own AdamW statistics. In full-network fine-tuning, all parameter groups can adapt to the new data from the first update.
- Matching update counts, batch sizes, and board-size order controls training exposure at the presentation level. The larger combined pool still supplies more distinct states and changes which examples repeat. The stratified arm includes intervention states shared with ordinary sampling.
- V2-B solved two more validation puzzles than V2-A at the matched budget. The paired interval spanned −3.40 to +4.20 percentage points. More training seeds are needed to measure how stable this difference is.
- A legacy regression check can detect forgetting after fine-tuning on a shifted distribution. Both models improved the overall v0.1 validation solve count, while V2-B's 8×8 action accuracy fell by 2.50 points. Inspect size-specific results alongside aggregate scores.

## Phase 6C

- Set NLL rewards total probability on correct actions. Uniform-target cross-entropy also rewards spreading probability among them. On validation states with several correct moves, set NLL alone put 90.01% of the correct-set probability on the top correct choice, compared with 35.98% under cross-entropy and 39.11% under the hybrid.
- Set NLL alone reached 98.91% top-1 accuracy on sampled validation states and solved 62.67% of full puzzles. The hybrid reached 98.60% top-1 and solved 72.53%. The different rankings make it important to choose a training objective using the rollout metric the project aims to improve.
- The combined-data runs share the exact ordered batches within a seed. Separate model and sampling RNG streams let the scratch run change initialization while preserving training exposure. The pretrained run's advantage measures the effect at the shared budget and learning rate.
- Each bootstrap draw retains all compared seed outcomes for a sampled puzzle. The resulting interval reflects puzzle variability for the trained models. The seed-specific differences and sample standard deviations describe the variability observed across three training seeds.

## Phase 6D

- Independent evaluation freezes the model, baselines and primary metric before any test predictions. A validation gate catches incompatible loading or preprocessing without spending the test benchmark on debugging.
- Sampled-state accuracy and puzzle completion answer different questions. A legal action can make an otherwise valid puzzle unsolvable, and later steps can still be legal. A recorded policy path lets the expert label the first such error after decisions are complete.
- A puzzle gives one randomized-policy solve probability estimated from its trials. Larger boards make up most of this dataset, so compare the dataset-weighted solve rate with the equal-size macro solve rate.
- The largest policy probability describes mass on a selected action. With several equally valid choices, the uniform expert target assigns less than 100% mass to its selected action even though that action is correct.
- A deployment artifact keeps weights and input metadata. Optimizer statistics, random-number state and training logs belong in the training checkpoint. Validate the portable model with both exact tensor fingerprints and same-device predictions.

## Phase 7A

- The Markov state includes the current board and episode bookkeeping. The policy observes the board through the same ten feature planes used during supervised learning. The mask constrains the action distribution to placements that respect the immediate game rules.
- A local legal move can create a position with no solution. As long as legal placements remain, the environment continues. The terminal reward reflects observable completion or a dead end without consulting an expert.
- Sparse rewards place credit at the outcome. With gamma = 1.0, a solve returns +1 regardless of the order of legal placements. The future learner applies discounting when computing returns.
- A time limit interrupts a live trajectory and keeps its observation available to estimate continuation value. Natural completion and failure end the task and use their terminal rewards.
- Reset sampling and agent sampling use separate random streams. This lets you change a sampling policy while replaying the same sequence of layouts for verification.

## Phase 7B

- A rollout stores the action, its behavior log probability and the mask used to select it. A greedy rollout has a deterministic action law, so its behavior log probability is zero for the chosen action.
- The final observation is part of the transition that ended an episode. Reset produces a separate initial observation, and a horizon can end while an episode is still live. A future value function uses those distinctions to build targets.
- Sparse terminal rewards make discovery the first challenge. At 8×8, stochastic V2-D observed 226 solves in 500 training-layout episodes. The two uninformed policies observed zero in their matched runs.
- Monte Carlo returns carry a terminal signal backward through a completed episode. At a discount below 1 the signal shrinks with distance. Early dead ends receive less attenuation than late dead ends.
- Measure rollout throughput through the whole loop. Faster model inference can have little effect when the CPU spends most of its time executing environments and encoding observations.

## Phase 7C

- The state-value function averages future return under a policy. A board can have several legal actions with different outcomes, so a value estimate and a move probability describe different quantities.
- Global average and max pooling let one critic read several board sizes while the actor keeps cell-level logits. Sharing the convolutional features avoids a second backbone pass.
- The copied actor starts with its original greedy behavior. The critic starts near zero under an independent seed. Separate backward checks show which head and shared layers receive gradients.
- The collector can reuse the next decision's value for a continuing board. A terminal board contributes zero, and a truncated board uses its own saved final features.
- A CPU rollout replica can receive both heads from a CUDA instance at a collection boundary. Identify the copied tensors in the resulting rollout so their log probabilities and values can be associated with the correct behavior policy.

## Phase 7D

- A policy gradient gives more weight to actions whose outcomes beat the baseline. With a positive advantage, PPO stops rewarding a probability increase beyond the upper clip point. For a negative advantage, the plateau is on the low side.
- A time limit ends the sequence of observed rewards. The board can still have future value. This is why the TD bootstrap and the GAE trace need different masks.
- Compute targets before normalizing advantages. The critic predicts reward units. A constant batch yields zero normalized policy signal, although the value and entropy terms can still have gradients.
- The first update reduced value MSE while explained variance stayed near zero. Predicting a better overall mean can reduce error without learning which boards are promising.
- Small average categorical KL can coexist with a different greedy move whenever two legal actions were nearly tied. Moving the shared backbone through the critic changed 77 of 2,048 greedy actions even though its actor head received no gradient.
- Track stochastic training returns separately from paired greedy validation. The highest training solve rate in the five-cycle run came from the policy collecting cycle five, before its update. The final greedy policy lost five validation solves.

## Phase 7H.1

- Action accuracy asks whether the selected cell belongs to a solution on a sampled state. Solve rate asks whether a whole episode finishes. Several moves may be correct early on. A single legal mistake can make completion impossible, and later decisions then occur on states outside the sampled solution prefixes.
- Greedy commits to the first choice. DFS keeps alternatives. On validation board 837, RL-P2 top-2 DFS returned to the first two placements and tried a different third move. Seven backtracks recovered a solution. A rank cutoff can also hide the only viable move.
- Beam search shares work across a layer. Adding log probabilities scores a sequence of decisions. Two sequences can reach the same board with different scores. Keeping the better one before pruning leaves room for more distinct boards.
- MRV chooses the unfilled row with the fewest legal options. Every solution must fill it. The network can order those options without changing completeness. On these 25 boards the hybrids expanded fewer nodes on average than classical MRV, while neural inference added latency.
- A transposition table remembers which states the search has finished exploring. A policy cache remembers their predictions. Effective deduplication can leave the cache with no repeat queries. A timeout means work remains and gives no proof about solvability.

See the [measured comparison](phase7h1.md#development-smoke-measurements).

## Phase 7H.2

- A matched MRV comparison keeps the chosen row and forward checks fixed. Neural ranking changes which legal candidate is tried first. V2-D hybrid visited 47.6% fewer development nodes and still had 3.6 times the median classical latency once inference was included.
- A practical deadline can change the observed solve rate of a complete method. Both full DFS arms solved all validation puzzles with deterministic count caps. Their CPU deadline runs stopped early on six and eight puzzles.
- A verified cascade solve can come from either stage. The independent run observed 482 neural solves and 18 classical recoveries. An observed 500/500 has a Wilson lower bound of 99.24%.

See [the full search study](phase7h2.md).
