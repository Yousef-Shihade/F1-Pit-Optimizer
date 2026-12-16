# Race problem specification

**Research question.** How much race time can a learned pit strategy save by reacting to tire wear and safety-car periods, compared with a fixed pre-race plan and a planner that updates every lap?

The experiment follows one car over a fixed race distance at one circuit in dry conditions. The outcome is elapsed time in seconds. Circuit, seasons, starting tire inventory, and the corresponding dry-tire rules will be set from the data audit and documented before calibration. This model measures an individual car’s elapsed time. Race position would require modeling opponents, traffic, and overtaking.

## One simulator step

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
| Age-plus-pace observation | The common observation plus a summary of recent completed green-flag laps in the current stint, adjusted for expected pace at that race progress. Represent the initial lack of history explicitly. |
| Legal actions | Stay out or stop for an available dry compound. The action mask enforces inventory and the modeled dry-race rules, including whether enough laps remain to finish legally. A lap-end stop for a set that would never be raced is excluded. |

At a stop, the simulator removes one set from inventory and resets tire age to zero for a fresh set. Staying out keeps the current set and increments its age. For the first simulator, we model unused sets of the same compound as interchangeable and fresh. Track phase and true wear can affect lap time. The policy sees current track phase and tire age, and the pace variant can infer some of the unobserved wear. This creates a partially observed decision problem in the richer simulation.

## Reward and objective

Let $L_t$ be the modeled lap time on the existing tires, before adding pit loss. Let $P_t$ be the incremental time lost to a stop on that step, with $P_t=0$ when the car stays out. The per-step reward is $r_t=-(L_t+P_t)$.

We use a finite race horizon with discount factor $\gamma=1$. Maximizing the expected sum of rewards is equivalent to minimizing expected total race time. The timer and reward use the same accounting. A pit loss is charged once, on the lap when the stop occurs.

**Worked example.** With 20 laps left including this one, an end-of-lap stop leaves 19 laps on the new set. If it costs 18 seconds and the new set saves one second on each subsequent lap, the stop saves one second overall under those assumptions.

## Comparisons and output

| Strategy | Purpose |
| --- | --- |
| Fixed pit schedule | Tune a legal schedule on training and validation scenarios, then commit to the pit windows and compounds before each test race. |
| Rolling planner | At each lap, compare feasible future pit schedules using the fitted model and the information then available. |
| Tabular Q-learning | Learn from simulated races with epsilon-greedy exploration. Train variants with age alone and with age plus recent pace, using the same tuning budget. |
| Exact backward dynamic programming | On a simplified race with a known model and fully observed state, compute a reference optimum to check the simulator and the learned policy. |

Run strategies on paired scenarios with the same starting tires and underlying conditions. Measure **baseline race time minus policy race time**, so a positive number means the policy saved time. Report uncertainty, the distribution of race-time differences, stop counts, and decisions under predictable wear, faster-than-expected wear, and safety-car periods. Tune on training and validation scenarios and evaluate on held-out scenarios. Historical replays check model accuracy under recorded strategies. Alternative strategy gains are measured in the simulator.

## Data audit handoff

For each candidate circuit and race weekend, inventory laps and stints with usable lap times, compound and tire age, pit-entry and pit-exit timing, and time-stamped race-control records. Flag gaps and check for enough comparable dry races to hold out whole weekends. Prefer evidence for the circuit and seasons over a predetermined venue. If there are few observed stops under a safety car, test a range of safety-car pit-loss assumptions and label it as a sensitivity analysis.

## Examples for checking the implementation

| Case | Expected outcome |
| --- | --- |
| Stay out on tires that have run 12 laps | The compound stays the same and its age at the next decision is 13. |
| Run a 90-second lap and pit for fresh tires with an 18-second loss | The timer advances 108 seconds, the reward is −108, and the next lap starts on the new set at age zero. |
| A safety car is announced halfway through the lap | The policy’s current action was already chosen. The announcement is available at the next decision. |
| Two laps remain and the modeled rules require the car to race on another compound | The car must stop at the end of the current lap for an available set of a different compound. |

## Course references

- Lecture 3, Markov decision processes and dynamic programming
- Lecture 5, model-free control and Q-learning
- Lecture 8, planning and models
- [Final project guidelines](../GuideLine/FinalProjectGuideline.pdf)
