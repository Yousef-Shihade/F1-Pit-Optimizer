# Pit strategy benchmarks

This module establishes reproducible, model-based reference policies for adaptive pit-stop optimization. Each policy controls the same 62-lap single-car environment, with identical tire inventory, action constraints, and race-time objective. The resulting benchmarks quantify the value of adapting to observed race conditions before training a reinforcement learning policy.

## Methodology

### Finite-horizon dynamic programming

For an additive planning model, let $x_t$ consist of the lap index, current compound, tire age, remaining tire inventory, and previously used compounds. Let $g_t(x_t)$ be the projected lap-running time and $p_t$ the projected incremental stop loss. With deterministic state transition $f(x_t,a)$, the minimum remaining cost is

$$V_t(x_t)=\min_{a\in\mathcal{A}(x_t)}\left[g_t(x_t)+\mathbf{1}_{\{a\ne 0\}}p_t+V_{t+1}(f(x_t,a))\right].$$

The terminal cost is zero for a legal dry-race finish and infinite otherwise. The memoized Bellman recursion enumerates feasible actions using the same legality function as `RaceEnv`. In the deterministic specialization with known costs, it yields an exact minimum. The rolling policies use the recursion to optimize a forecast that is revised after each observation.

### Reference policies

| Policy | Information and optimization |
| --- | --- |
| Fixed schedule | Optimize an open-loop schedule using mean costs over the training scenarios. Stop laps and compounds are fixed before the race. |
| Rolling age | Replan every lap using the current tire state, inventory, and observed track phase. Future costs are marginal expectations estimated from training scenarios. |
| Rolling pace | Use the same rolling planner and additionally update the current compound's estimated degradation from completed green-flag pace residuals. |

The fixed and rolling strategies share the training-derived prior. At each rolling decision, the known current phase determines the expected incremental pit penalty; future phases remain uncertain. The pace variant uses an approximate shrinkage update toward the prior mean wear rate. For residual $e$, prior mean $\mu$, prior wear variance $\sigma_k^2$, nominal wear rate $k_0$, effective age $\tilde a=\max(1,a-2)$, and lap-residual variance $\sigma_e^2$, the estimate is

$$\hat k=\mu+\frac{\tilde a\sigma_k^2}{\tilde a^2\sigma_k^2+\sigma_e^2}\big[e-(\mu-k_0)\tilde a\big].$$

The estimate is nonnegative after quantization to the nearest candidate on a five-point grid centered on the prior mean, with spacing equal to half the calibrated wear-variation scale. The effective age approximates the ages of the last three completed laps. Quantization permits reuse of memoized value tables. The policy sees only the observation and legal-action mask. Actual degradation, future phase windows, and future lap and pit noise remain hidden.

## Experimental design

All cases use the frozen [calibrated model](../03_race_simulator/artifacts/model.json), a fresh medium starting set, and two sets per compound in total. The simulation protocol defines three equally weighted families.

| Family | Simulated conditions |
| --- | --- |
| Predictable wear | Nominal compound degradation; green running with lap and pit noise. |
| Fast wear | Green running; each compound's wear rate increases by 0.75–1.75 times the fitted between-stint wear scale, with independent uniform draws. |
| Safety car | Random compound wear deviations; one SC window of two to four laps beginning between laps 12 and 51 inclusive, plus a 50% chance of a separate one- or two-lap VSC window. |

The prior and fixed schedule use 384 training scenarios (128 per family). Validation uses 192 independent paired scenarios (64 per family), producing 576 strategy rollouts. Each policy receives identical underlying lap noise, compound degradation, pit noise, and phase windows within a pair. A scenario's seed is determined from its split, family, and replicate number using [protocol version 1](../03_race_simulator/scenario_protocol.py). The training, validation, and final test seed ranges start at 100,000,000, 200,000,000, and 300,000,000, respectively; each family occupies its own million-seed block. Test seeds are used in the [held-out study](../06_experiments/README.md).

The primary outcome is fixed-schedule time minus strategy time. Positive values represent time savings. The uncertainty intervals are percentile bootstrap 95% confidence intervals for the paired mean, with 3,000 resamples per comparison. Win fractions and stop counts describe the trade-offs across cases. The validation cohort supports policy selection. The [final comparison](../06_experiments/README.md) uses independent test cases.

## Verification

| Check | Result |
| --- | --- |
| Six-lap race with known SC and VSC windows | 450 legal schedules enumerated via the environment |
| Minimum time from exhaustive search and DP | Both 724.605842 s, agreement within $10^{-8}$ s |
| Full 62-lap known-cost replay | DP optimum and environment time both 6,459.635940 s |
| Optimal stop in the known-cost full race | End of lap 20, medium to soft |
| Paired validation rollouts | 576 completed legal races with reward and time accounting checked |

The full-race deterministic reference uses SC on laps 20–22 and VSC on laps 43–44. Its exact solution provides a check on the planning objective with known future phases. The benchmark policies receive phases only as they become observable.

## Validation results

Optimization of the training mean costs yields a one-stop fixed schedule, starting on medium tires and switching to soft at the end of lap 28. Its expected training-cohort elapsed time is 6,313.92 seconds. This schedule follows the fitted model, including its limited soft-tire calibration support.

| Scenario | Fixed mean race time (s) | Rolling age savings (s) | Rolling pace savings (s) | Rolling pace 95% CI (s) | Pace win rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predictable wear | 6,222.49 | −0.40 | −2.36 | [−3.16, −1.56] | 25.0% |
| Fast wear | 6,278.81 | −0.03 | −0.06 | [−1.09, 0.92] | 42.2% |
| Safety car | 6,423.68 | +2.82 | +8.28 | [4.25, 12.25] | 62.5% |

![Paired mean strategy savings, bootstrap intervals, and the distribution of rolling pace results](figures/baseline_comparison.png)

Under predictable wear, updating the degradation estimate from noisy laps reduces performance by 2.36 seconds on average. The fast-wear case has similar mean elapsed times across the policies, despite the rolling pace variant taking 1.44 stops on average compared with one stop for the other policies. In safety-car scenarios, rolling age saves 2.82 seconds on average (95% CI [−0.93, 6.67]) and rolling pace saves 8.28 seconds. Rolling pace saves 5.46 seconds relative to rolling age within this family. The [Q-learning experiments](../05_rl_training/README.md) use these same paired validation cases to evaluate learning under the same information boundaries.

### Strategy timing example

The first validation case whose SC begins within ten laps before or on the fixed stop lap is shown below (seed 202000001). This selection uses scenario timing alone, independently of performance. Both rolling policies pit on lap 21 during the observed caution and gain time compared with the fixed schedule. The pace variant subsequently takes an additional stop on lap 45, which reduces its advantage in this particular race. The rolling age and pace strategies finish 39.35 and 16.34 seconds ahead of the fixed schedule, respectively. The curves show cumulative elapsed-time savings, and the upper panel shows when each compound is raced.

![Compound stints and cumulative paired time differences for one safety-car validation race](figures/example_strategies.png)

## Reproduction

From the project root, use Python 3.12, the pinned simulator dependencies, and the committed model artifact.

```powershell
python -m pip install -r 03_race_simulator/requirements.txt
python 04_baselines/benchmark_baselines.py
```

Two successive local executions reproduced identical SHA-256 hashes for both JSON artifacts, the per-race CSV, and both figures.

| File | Contents |
| --- | --- |
| `strategies.py` | Expected-cost priors, exact Bellman planner, and observation-based policies |
| `benchmark_baselines.py` | Independent enumeration check, paired validation, bootstrap intervals, and figures |
| [artifacts/fixed_schedule.json](artifacts/fixed_schedule.json) | Optimized fixed schedule with the complete 62-action sequence |
| [artifacts/benchmark_summary.json](artifacts/benchmark_summary.json) | Model SHA-256, protocol version, results, and verification evidence |
| `output/validation_races.csv` | Reproducible per-seed race times and stop counts for all strategies |
| `figures/` | Validation comparison and decision-timing visualization |

## Limitations

- The results are conditional on calibrated linear wear, synthetic phase timing, and independent lap and pit noise. The bootstrap intervals measure variation across these generated scenarios; calibration uncertainty and real-world transfer require separate analysis.
- The rolling planner optimizes expected additive future costs. It does not explicitly model future phase beliefs conditional on phase history or the value of acquiring information before deciding.
- The pace update approximates the wear likelihood using an effective tire age and a one-lap noise scale. It can overreact to noisy pace or miss unexpected degradation. Its grid limits the range of inferred wear rates.
- Long soft-tire stints and estimated caution-related pit benefits depend on sparse historical support. Alternate wear curves and pit-loss assumptions are important sensitivity dimensions when evaluating learned policies.
