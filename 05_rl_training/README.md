# Reinforcement learning policies

[Pace-aware Double DQN](../06_experiments/learning_study/README.md#pace-aware-double-dqn) saved 10.12 seconds against fixed on safety-car races but lost 7.83 seconds under predictable wear. The equal-family advantage over fixed remains uncertain.

[Independent training replication](../06_experiments/learning_study/README.md#independent-training-replication) found no reliable gain beyond initialization across 12 new agents and 2,048 safety-car races. Estimated savings were -0.03 seconds per race (95% interval from -0.29 to +0.24). Earlier comparisons below use the original three agents.

This module trains two tabular Q-learning policies for the calibrated 62-lap Singapore race. The experiment isolates the contribution of recent pace information while holding the simulator, training cases, legal-action constraints, initialization, learning procedure, and validation protocol constant.

## Methodology

### Discrete observation representation

The agents use public information at each lap-start decision. The following features define a sparse Q-table key.

| Feature | Representation |
| --- | --- |
| Laps remaining | Exact integer |
| Current compound | Soft, medium, hard |
| Tire age | Fresh set (age zero), then consecutive bands of the selected width |
| Inventory | Exact remaining count for each compound |
| Used compounds | Three-bit mask |
| Track phase | Green, SC, VSC |
| Recent pace (pace variant only) | Unavailable, residual below −0.35 s, [−0.35, 0.35) s, [0.35, 1.0) s, or at least 1.0 s |

The residual is the mean over up to three completed clean green-flag laps, relative to nominal compound and age-dependent pace. The age-only agent uses the same state key with a constant pace category. Age aggregation reduces the number of table entries and the exact inventory and lap count preserve the ability to enforce the dry-finish constraints. The representation is partially observable and aggregated, so a learned Q value approximates the expected return for observations in its bin.

### Q-learning and exploration

The policy selects among the actions allowed by the environment mask. Epsilon-greedy exploration samples a uniformly random legal action with probability $\epsilon$ and otherwise selects the action with the largest Q value. The tabular off-policy temporal-difference update is

$$Q(z_t,a_t)\leftarrow Q(z_t,a_t)+\alpha_n\left[r'_t+\max_{a'\in\mathcal{A}_{t+1}}Q(z_{t+1},a')-Q(z_t,a_t)\right].$$

Here $z_t$ is the encoded observation, $\gamma=1$, and the future-value term is zero at termination. The learning rate follows $\alpha_n=\alpha_0/\sqrt{1+n/40}$, where $n$ is the number of prior updates for the state-action pair and $\alpha_0$ is selected by validation. Exploration decreases from 0.25 toward 0.03 during the first 80% of the 6,000-episode schedule, then remains at 0.03. Evaluation is greedy with exploration disabled.

### Model-informed initialization and reward shaping

To make learning feasible over a long finite horizon, the full-race agents use the training-derived expected-cost dynamic programming model from the [strategy benchmarks](../04_baselines/README.md). Both variants use the same initializer with no dependence on the pace category. Initial Q values approximate the shaped one-step return under the expected-cost model for the representative tire age in each bin. Unvisited states and actions retain these model-informed starting values. This makes the full-race policies hybrid model-initialized Q learners, with improvements learned from simulated transitions and updates to a discrete table. A separate cold-start experiment checks the core algorithm independently.

Let $V(x_t)$ be the expected remaining cost from the prior's exact planner for the observed planning state $x_t$. Let $b_t(\phi_t)$ be the nominal fresh-medium lap reference at the observed phase, including the start penalty, and $\bar b_t$ the same lap's prior expected reference. The transformed reward is

$$r'_t=r_t+b_t(\phi_t)-\bar b_t+V(x_t)-V(x_{t+1}).$$

The phase-reference difference is exogenous within a paired scenario. The prior value difference is potential-based shaping and telescopes to $V(x_1)$ because the terminal value is zero. Therefore, with $\gamma=1$, the shaped return differs from the environment return by a scenario-specific, policy-independent constant. Removing the dominant common running-time component reduces the size and noise of TD targets. The environment still returns negative elapsed seconds, and all reported race times use its original reward and clock. Each training episode checks both the time accounting and the telescoping identity.

The initializer and the shaping function use only the frozen calibrated model, 384 prior-fitting training scenarios, and the current public planning state. Actual wear deviations and future phases remain hidden. The full-race comparison is consequently against strong model-based policies with equivalent public information.

## Experimental design

### Hyperparameter selection

We screen a Cartesian grid of initial learning rates (0.05 and 0.10) and age-bin widths (three and five laps). The smaller learning rate places greater weight on the model-informed initialization, while the coarser age bin pools more observations. Each setting receives the same 3,000-episode prefix of the full training schedule under both observation variants and exploration seeds 17 and 29. All 16 trials use matched training scenarios and the same 192 validation cases. The criterion is the mean paired gain across both variants and both seeds, selecting one shared configuration before the six full training runs. This controls the training settings in the pace-information ablation.

| Initial learning rate | Age width 3 | Age width 5 |
| --- | ---: | ---: |
| 0.05 | **+0.388 s** | +0.209 s |
| 0.10 | +0.088 s | +0.069 s |

The selected initial learning rate is 0.05 with three-lap age bins. The tuning grid comprises 48,000 training episodes. Its small differences in mean time savings are conditional on the chosen validation cohort and finite trial budget.

![Matched hyperparameter grid evaluated on the paired validation cases](figures/hyperparameter_grid.png)

### Exploration sensitivity

After the main test, we ran 12 additional validation-only training runs (72,000 episodes). We varied the starting exploration probability, retained the same decay endpoint, scenarios, three seeds, learning rate and age bins, and reused the original 0.25 runs. Each entry below is the mean gain over fixed at 6,000 episodes. This diagnostic had no role in test policy selection.

| Initial exploration | Age (s) | Pace (s) |
| ---: | ---: | ---: |
| 0.10 | +0.80 | +0.28 |
| 0.25 | +0.75 | −0.04 |
| 0.40 | +0.46 | +0.30 |

The preferred setting varies by observation variant. The larger pace table has more unseen validation decisions across all three settings. The plotted seed spread matters when interpreting small mean differences. [Trial records](artifacts/exploration.csv)

![Greedy validation results and state coverage at different exploration rates](figures/exploration.png)

### Full training and checkpoint selection

| Setting | Value |
| --- | --- |
| Observation variants | Age, age plus pace |
| Shared initial learning rate / age width | 0.05 / three laps |
| Independent exploration seeds | 17, 29, 43 |
| Episodes per run | 6,000 (2,000 per scenario family) |
| Full-race selected-configuration training episodes | 36,000 across six runs |
| Checkpoints | 1,000, 3,000, and 6,000 episodes |
| Initialization diagnostic | Greedy prior policy at episode 0, excluded from trained checkpoint selection |
| Validation | 192 paired cases from protocol v1, 64 per family |
| Checkpoint selection | Maximize equal-weighted mean validation savings across the three training seeds, separately per variant |

Training uses round-robin scenario families with new seed replicates at each episode. The seed blocks begin at replicate 1,000, 11,000, and 21,000 for the three runs, disjoint from the 128 prior-fitting cases per family. Both observation variants use the same training cases per seed and the same checkpoint schedule. Validation is reused for checkpoint selection, and the [final evaluation](../06_experiments/README.md) uses independent test seeds and Singapore 2025. All three training-seed policies at the selected checkpoint are preserved.

For comparisons, first average each Q variant's race time over its three trained policies on a given scenario. Compute paired savings relative to each benchmark on the identical validation case. A percentile bootstrap over 3,000 resamples of paired cases yields a 95% interval for the mean conditional on the trained seeds. Seed-specific gains are reported separately. Validation intervals reflect generated-case variation and selection on this cohort, so we report generalization separately in the [held-out analysis](../06_experiments/README.md).

## Algorithm verification

The deterministic six-lap race includes a safety car on lap 3 and a virtual safety car on lap 5. The exact optimum was established in the baseline implementation through exhaustive enumeration of 450 legal schedules. A zero-initialized, exact-age Q table learns from 12,000 simulated episodes with exploration seed 2026, an initial learning rate of 0.30, and epsilon decaying from 0.50 to 0.08. Its only reward adjustment is the addition of a constant 100 seconds per lap.

| Method | Minimum or achieved race time (s) |
| --- | ---: |
| Exhaustive search | 724.605842 |
| Dynamic programming | 724.605842 |
| Greedy learned policy | 724.605842 |

The cold-start policy learned to switch from medium to soft at the end of lap 3 and matched the exact optimum within $10^{-8}$ seconds. This finite test is a check of the TD update, legal-action masking, reward accounting, and terminal target.

## Validation results

The age-only variant selects its 6,000-episode checkpoint, with 18,295–18,487 state rows across the three seeds. The pace-aware variant selects its 1,000-episode checkpoint, with 17,113–17,549 state rows. All six selected agents reproduce their checkpoint validation results after reloading. Both variants completed the same 6,000-episode training budget, and their full-budget checkpoints are also evaluated and retained for a controlled ablation.

### Learning progression

![Training savings under exploration and greedy validation scores across three seeds](figures/learning_curves.png)

The exploratory training return improves as learning progresses and epsilon decays. Random pit decisions account for part of the early time loss, so the greedy validation curve is the direct measure of trained policy quality. Across equally weighted validation families, the common prior policy initially saves 0.23 seconds relative to the fixed schedule. The selected age variant saves 0.75 seconds and the pace variant saves 0.17 seconds. The age learner improves on initialization by 0.52 seconds, while the pace learner is 0.07 seconds slower than the prior at its selected trained checkpoint. The seed ranges and nonmonotonic checkpoint scores show the variability of the finite training process. Optimal-policy convergence remains unverified in the partially observed 62-lap model.

### Comparison with pit-strategy benchmarks

Mean seconds saved relative to the fixed schedule are shown for the 192 paired validation scenarios. Q-learning estimates average over the three training seeds.

| Scenario | Rolling age | Rolling pace | Q-learning age | Q-learning pace |
| --- | ---: | ---: | ---: | ---: |
| Predictable wear | −0.40 | −2.36 | −0.78 | −0.62 |
| Fast wear | −0.03 | −0.06 | +0.01 | −0.27 |
| Safety car | +2.82 | +8.28 | +3.04 | +1.39 |

![Paired mean savings and 95% bootstrap intervals relative to the fixed strategy, alongside average pit counts](figures/validation_comparison.png)

The age-only policy saves 3.04 seconds on average in safety-car scenarios relative to the fixed schedule (95% bootstrap CI [−0.66, 6.90]), with individual training-seed means ranging from 2.02 to 4.46 seconds. The initial model-informed policy saves 1.13 seconds in this family, and training improves the age variant by 1.90 seconds. The rolling age planner achieves comparable mean savings, while the rolling pace planner saves another 5.24 seconds relative to the age learner. The selected pace-aware agent saves 1.39 seconds against the fixed schedule (95% CI [−2.33, 5.19]). Both learned policies' safety-car intervals span zero, and further held-out evidence is needed to establish their generalization.

In predictable wear, both learned policies lose time against the fixed schedule. In fast wear their mean gains are near zero. Additional pace categories expand the table and can produce sparse, noisy value estimates under a finite training budget. This is a plausible explanation for the observed trade-off; causal attribution remains uncertain.

### Matched training budget

Evaluating both observation variants at 6,000 episodes controls for the difference in selected checkpoint length.

| Scenario | Q-learning age (s) | Q-learning pace (s) |
| --- | ---: | ---: |
| Predictable wear | −0.78 | −1.18 |
| Fast wear | +0.01 | −1.90 |
| Safety car | +3.04 | +2.97 |

At equal training length, pace-aware Q-learning has similar safety-car savings to age-only Q-learning and larger losses under green running. The full-budget pace policy has much greater table coverage, with 1.49% unseen states in the safety-car cases. The results suggest that the discretized recent pace signal increases the learning challenge, even with the same initialization and training scenarios. Both the validation-selected and matched-budget checkpoints are frozen for subsequent experiments.

### Timing and coverage

![Distribution of first pit-stop timing for the two learned observation variants](figures/pit_timing.png)

Both selected variants use one stop throughout the green-running validation families. Safety-car scenarios shift first-stop timing and increase mean stops to 1.43 for age and 1.51 for pace. The early-selected pace agent's chosen action has zero prior TD updates on 57.39% of safety-car decisions (55.78% completely unseen states), compared with 0.45% and 0.42% for the age agent. As a result the early pace checkpoint frequently relies on model-informed decisions, which is an important limitation when interpreting its performance as learned behavior.

The full [training summary](artifacts/training_summary.json) reports the paired intervals, win fractions, per-seed results, stop counts, initialization comparison, and table coverage for every family and benchmark.

## Reproduction

Run from the project root in the same isolated Python 3.12 environment as the simulator.

```powershell
python -m pip install -r 03_race_simulator/requirements.txt
python 05_rl_training/tune_agents.py
python 05_rl_training/train_agents.py
python 05_rl_training/exploration_check.py
```

The tuning script writes the selected shared grid configuration, and the training script reads it automatically after checking the model and protocol identity. Training regenerates the benchmark prior, verifies the short-race Q policy, trains each agent, selects checkpoints, reloads the selected tables, verifies their greedy validation scores, and generates the results and figures. The model hash and seed schedule in the summaries identify the experiment inputs.

The independent 3,000-episode grid runs and full training reproduced identical SHA-256 checkpoint hashes for both observation variants and seeds 17 and 29 under the selected configuration. An earlier repeat under the 0.10, three-lap configuration also reproduced all three age-only checkpoint hashes for seed 17. The selected models are stored in compressed NPZ format with numeric arrays and can be loaded with the training-derived `ModelInitializer` using `QAgent.load` (pickle is disabled).

| File | Contents |
| --- | --- |
| `q_learning.py` | Observation encoder, prior initializer, sparse Q table, masked action selection, and update rule |
| `tune_agents.py` | Matched hyperparameter validation grid and configuration selection |
| `train_agents.py` | Training and verification, checkpoint evaluation and selection, paired results, and plots |
| `artifacts/tuning_summary.json`, `artifacts/tuning_scores.csv` | Hyperparameter configurations, per-trial outcomes, and selected settings |
| `artifacts/training_summary.json` | Model hash, seeds, selected episodes, numerical metrics, and selected policy hashes |
| `artifacts/checkpoint_scores.csv` | Greedy validation outcomes for each training seed and checkpoint |
| `artifacts/policies/` | Compressed selected Q tables, visit counts, and encoder settings for each seed |
| `artifacts/matched_budget/` | Additional full-budget policy tables for the matched training-length comparison |
| `output/` | Local training logs, candidate checkpoints, and per-race validation trajectories |
| `figures/` | Training curves, validation comparison, and pit-timing distributions |

## Limitations

- Coarse age and pace bands introduce state aliasing. Identical observations can correspond to different true wear or race conditions and have different optimal actions.
- With a finite training budget, rare phase, inventory, and pace combinations can retain their prior values. Validation tracks both unseen states and actions with zero TD updates.
- Model-informed initialization and shaping inherit calibration assumptions, including the sparse evidence for soft wear and safety-car pit penalties. The cold-start result applies to the simplified deterministic case.
- The agents use age and a short pace history as proxies for latent wear. Historical dynamics involving traffic, race position, changing weather, and tire thermal behavior lie outside this simulator.
