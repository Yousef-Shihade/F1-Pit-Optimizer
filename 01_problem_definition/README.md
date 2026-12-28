# Race problem specification

**Research question.** How much race time can a learned pit strategy save by reacting to tire wear and safety-car periods, compared with a fixed pre-race plan and a planner that updates every lap?

The experiment follows one controlled car over 62 laps at the Singapore Grand Prix in dry conditions. The outcome is elapsed time in seconds. Singapore 2023 is used for parameter fitting, 2024 for historical validation, and 2025 for final historical testing, as recorded in the [race split manifest](../02_data_audit/race_split.json). Every benchmark race starts on a fresh medium set with two sets per dry compound available in total, including the starting set. A legal finish requires running at least two distinct dry compounds.

## Decision methodology

The finite-horizon problem has a latent simulator state $s_t$, observable information $o_t$, feasible actions $\mathcal{A}(s_t)$, transition dynamics, and reward $r_t$. The policy selects an action using observations and the legal-action mask. True degradation, future race-control phases, and future time-loss noise are hidden. An observation-based policy therefore operates under partial observability; the deterministic, fully known-cost specialization admits exact dynamic programming..

### One simulator step

1. At the **start of lap** $t$, the policy sees the car’s current tires, the completed race history available to it, and the track phase known at that point.
2. It chooses **stay out** or commits to **pit at the end of lap** $t$ for an available soft, medium, or hard tire set.
3. The car runs the lap on its current tires. A stop adds an incremental time loss relative to staying out. The new compound takes effect on lap $t+1$.
4. The simulator updates the clock, tire age and inventory, and track phase for the next observation. The episode terminates after the scheduled distance.

This timing convention makes the cutoff explicit. A safety car announced after the decision becomes available at the next decision. When making historical observations, use time-stamped race-control information up to that cutoff. A flag summary for the whole current lap can reveal an event that happened later.

## State, observation, and legal actions

| Component | Definition |
| --- | --- |
| Simulator state | Lap index, elapsed seconds, tire compound and age, unused set counts, compounds used, track phase, and the underlying wear and race conditions needed to advance the simulation. |
| Common observation | Laps remaining, current compound, laps already run on that set, unused set counts by compound, compounds already used, and current track phase. |
| Age-plus-pace observation | The common observation plus the mean residual over up to three completed green-flag, non-pit laps in the current stint, relative to nominal pace, and an explicit history availability indicator. |
| Legal actions | Stay out or stop for an available dry compound. The action mask enforces inventory and the modeled dry-race rules, including whether enough laps remain to finish legally. A lap-end stop for a set that would never be raced is excluded. |

At a stop, the simulator removes one set from inventory and resets tire age to zero for a fresh set. Staying out keeps the current set and increments its age. Unused sets of the same compound are interchangeable and fresh. Track phase and latent wear affect lap time, and the pace observation provides indirect evidence about wear. The [simulator specification](../03_race_simulator/README.md) documents the tire-rule assumptions and the calibrated cost model.

## Reward and objective

Let $L_t$ be the modeled lap time on the existing tires, before adding pit loss. Let $P_t$ be the incremental time lost to a stop on that step, with $P_t=0$ when the car stays out. The per-step reward is $r_t=-(L_t+P_t)$.

We use a finite race horizon with discount factor $\gamma=1$. The objective is $\max_\pi \mathbb{E}_\pi[\sum_{t=1}^{62}r_t]$, equivalent to minimizing expected total race time. The timer and reward use the same accounting. A pit loss is charged once, on the lap when the stop occurs.

**Worked example.** With 20 laps left including this one, an end-of-lap stop leaves 19 laps on the new set. If it costs 18 seconds and the new set saves one second on each subsequent lap, the stop saves one second overall under those assumptions.

## Experimental protocol

### Research context and algorithm choice

The experiment asks two distinct questions. Does a strategy beat a fixed pre-race plan, and how much do temporal-difference updates add beyond an informed starting policy? A third comparison holds training length constant to measure the value of recent pace. These comparisons matter because the starting policy already knows how current track phase changes the expected pit cost.

Four discrete actions and an explicit feasibility mask make it practical to inspect every candidate action in a visited state. Tabular Q-learning supports off-policy updates from exploratory races and exposes visit counts, which show where a model-based prior still drives behavior. Its main cost is sparse coverage after adding pace categories. Discretization and latent wear preclude a general optimality claim for the full race. The six-lap fully specified experiment provides a separate correctness check.

Fieni et al. compare a learned strategy with mathematical optimization while jointly modeling energy, tire wear and stop timing. We adopt the idea of an exact reference in a smaller deterministic setting. Méndez and Thraves examine deep RL with rivals and overtaking. Our single-car experiment isolates elapsed time and the information available at each stop. Different objectives, disturbances and race models make direct comparisons of seconds across studies inappropriate. [Fieni et al., Benchmarking Learning-Based Formula 1 Race Strategies](https://arxiv.org/abs/2512.21570v2), [Méndez and Thraves, AI-Assisted Decision Support for Formula 1 Pit-Stop Strategy](https://arxiv.org/abs/2611.26909).

### Comparators

| Strategy | Purpose |
| --- | --- |
| Fixed pit schedule | Optimize a legal schedule on training scenarios and commit to the exact stop laps and compounds before each race. |
| Rolling planner | At each lap, compare feasible future pit schedules using the fitted model and the information then available. |
| Tabular Q-learning | Learn from simulated races with epsilon-greedy exploration. Train variants with age alone and with age plus recent pace, using the same tuning budget. |
| Exact backward dynamic programming | On a deterministic race with known costs, compute a reference optimum to check the simulator and planning implementation. |

Strategies are evaluated on paired scenarios with the same starting tires and underlying conditions. The primary metric is **baseline race time minus policy race time**, so a positive number means the policy saved time. Secondary metrics include stop count, win fraction, the distribution of paired differences, and uncertainty in mean savings. The [scenario protocol](../03_race_simulator/scenario_protocol.py) defines predictable wear, faster-than-expected wear, and safety-car families with disjoint training, validation, and test seed namespaces. Historical replays check model accuracy under recorded strategies, while alternative strategy gains are estimated from paired simulation. The [held-out study](../06_experiments/README.md) uses the test seeds and 2025 historical replay.

## Verification results

| Check | Result |
| --- | --- |
| Gymnasium API and deterministic seed reproduction | Passed |
| Masked random full races | 16 legal finishes with consistent accounting |
| Six-lap known-cost dynamic programming | Agrees with exhaustive enumeration of 450 legal schedules to within $10^{-8}$ s |
| Full-race known-cost dynamic programming | Optimal predicted time and environment replay agree at 6,459.636 s |
| Cold-start Q-learning on the six-lap deterministic race | Greedy time agrees with the exact 724.605842 s optimum within $10^{-8}$ s |

These are implementation checks for the objective, timing, and feasibility model. The [simulator verification](../03_race_simulator/artifacts/simulator_check.json), [planning benchmark results](../04_baselines/artifacts/benchmark_summary.json), and [training results](../05_rl_training/artifacts/training_summary.json) preserve the numerical evidence.

![Paired race illustration with the same underlying phase windows](../03_race_simulator/figures/simulator_example.png)

### Decision and accounting invariants

| Case | Expected outcome |
| --- | --- |
| Stay out on tires that have run 12 laps | The compound stays the same and its age at the next decision is 13. |
| Run a 90-second lap and pit for fresh tires with an 18-second loss | The timer advances 108 seconds, the reward is −108, and the next lap starts on the new set at age zero. |
| A safety car is announced halfway through the lap | The policy’s current action was already chosen. The announcement is available at the next decision. |
| Two laps remain and the modeled rules require the car to race on another compound | The car must stop at the end of the current lap for an available set of a different compound. |

## Reproduction

From the project root in an isolated Python environment, use the pinned simulator dependencies and committed calibrated model artifact.

```powershell
python -m pip install -r 03_race_simulator/requirements.txt
python 03_race_simulator/verify_simulator.py
python 04_baselines/benchmark_baselines.py
```

The [data audit](../02_data_audit/README.md) documents the historical selection and acquisition process. The shared legality function is implemented in `03_race_simulator/race_model.py` and used by both the environment and exact planner.

## Limitations

- Elapsed-time optimization describes one car. Position, traffic, overtaking, team interactions, and pit queues require additional state and dynamics.
- Fresh interchangeable tire sets and fixed initial inventory are modeling assumptions. Actual tire history and available sets vary by driver and weekend.
- Race phases are represented at lap boundaries. Within-lap decisions and exact race-control timing would require a finer-grained environment.
- The observation summary can only partially identify latent tire wear. The fitted model and empirical scenario distributions constrain the validity of policy gains, particularly under sparse SC/VSC evidence.

## Method references

- Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018). Markov decision processes, dynamic programming, and Q-learning.
- [Heilmeier et al., *Virtual Strategy Engineer* (2020)](https://www.mdpi.com/2076-3417/10/21/7805). Simulation and pit-strategy modeling in circuit motorsport.
