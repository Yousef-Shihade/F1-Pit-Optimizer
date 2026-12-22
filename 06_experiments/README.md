# Held-out strategy evaluation

[Pace-aware Double DQN](learning_study/README.md#pace-aware-double-dqn) saved 10.12 seconds against fixed on safety-car races but lost 7.83 seconds under predictable wear. The equal-family advantage over fixed remains uncertain.

[Independent training replication](learning_study/README.md#independent-training-replication) found no reliable gain beyond initialization across 12 new agents and 2,048 safety-car races. Estimated savings were -0.03 seconds per race (95% interval from -0.29 to +0.24). Earlier comparisons below use the original three agents.

The rolling pace planner achieved the largest mean savings in simulated safety-car races. The age-only Q learner closely matched the rolling age planner. Under predictable wear the fixed plan was fastest on average.

## Experimental design

The test cohort uses protocol v1 replicates 0–127 per family, beginning at seeds 300000000, 301000000 and 302000000. Each of the 384 races starts on medium tires with identical exogenous conditions across strategies. The reference stops on lap 28 for soft tires. The evaluator verifies model and policy hashes, rebuilds the prior from 384 training cases and checks the fixed action sequence before testing.

The selected age and pace checkpoints come from 6,000 and 1,000 episodes respectively. The additional pace checkpoint at 6,000 episodes controls for training length. All policies act greedily using public observations and legal actions. The early pace policy frequently relies on its model-informed initialization in validation. [Training methodology](../05_rl_training/README.md)

For each scenario, average elapsed time over the three trained seeds per Q variant, then subtract that time from the reference time. Positive values favor the evaluated strategy. Each interval uses 5,000 paired bootstrap resamples of whole scenarios within a family (random seed 606). The intervals describe variation across simulated races conditional on these trained policies. They exclude calibration uncertainty and have no adjustment for multiple comparisons.

## Test results

Mean seconds saved per race relative to the fixed schedule follow below.

| Policy | Predictable wear | Fast wear | Safety car | Safety-car 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Rolling age | −0.32 | +0.21 | +2.98 | [0.47, 5.47] |
| Rolling pace | −1.22 | +0.60 | +12.33 | [8.98, 15.72] |
| Q age | −0.42 | +0.22 | +2.98 | [0.47, 5.48] |
| Q pace | −0.46 | +0.10 | +2.47 | [−0.03, 4.91] |
| Q pace at 6,000 episodes | −0.83 | −2.58 | +3.61 | [1.41, 5.80] |

![Paired test savings by family with separate horizontal scales](figures/test_gains.png)

At equal training length, adding pace saved 0.64 seconds relative to Q age in safety-car cases, with an interval of [−0.56, 1.77]. Under fast wear it cost 2.80 seconds [2.17, 3.38]. These results give little support for a consistent benefit from the discretized pace signal.

The age learner changed the fixed schedule in 96.1% of safety-car runs, stopped first on lap 24.93 on average and made 1.42 stops per race. Every replacement set it chose was soft. The rolling pace planner also used medium replacements. Mean gains conceal downside risk. Q age beat the fixed plan in 55.5% of safety-car scenarios, with a fifth percentile of −20.26 seconds. Rolling pace won 69.5% with a fifth percentile of −13.50 seconds.

The [paired comparisons](artifacts/comparisons.csv) include median gains, win rates, fifth percentiles and the range of seed-specific means. The [behavior table](artifacts/behavior.csv) reports mean replacement counts by compound, first-stop lap and the fraction of complete action sequences differing from fixed. Behavior averages over individual runs.

## What the Q updates contributed

The following two exploratory checks were added after examining the test results. Both use the original frozen policies and cases. They provide diagnostics on this cohort, with no additional independent test sample.

The common starting policy chooses the highest initial Q value in each encoded state. It uses the training-derived planner and representative age bins. The rolling age planner uses exact tire ages, making it a different comparator. All 3,456 learned test trajectories were replayed and checked for identical race times against the main analysis.

![Paired savings relative to the untrained policy](figures/learning_effect.png)

In safety-car races the starting policy already saved 2.39 seconds over fixed. Age-only training added 0.59 seconds [−0.38, 1.63]. The selected pace policy changed the starting schedule in only 7.8% of runs and added 0.08 seconds [−0.25, 0.43]. At 6,000 episodes the pace agent gained 1.22 seconds [0.22, 2.27] over initialization in this family, but lost 2.79 seconds [2.20, 3.39] under fast wear. The evidence for improvements depends on the benchmark and race conditions. [Paired estimates](artifacts/learning_effect.csv)

### Separating caution periods from wear

The safety-car family also varies the underlying wear rates. For each of its 128 cases we removed SC and VSC windows while retaining the identical wear draws and standardized noise. We subtracted each policy's gain over fixed under green running from its gain with cautions. The difference includes the effect of changed lap multipliers, stop costs and policy responses.

The rolling pace advantage increased by 4.62 seconds [1.89, 7.34] with cautions. Its 12.33-second mean advantage in the original family also includes 7.71 seconds of advantage in the corresponding green races. The age learner's advantage increased by 2.63 seconds [0.13, 5.19]. These contrasts are conditional on the simulated phase model. Both checks use 5,000 paired bootstrap draws per comparison, with random seeds 606 and 607 respectively. [Phase contrasts](artifacts/phase_contrast.csv)

## How far do the simulations extrapolate?

The 41 clean training laps on soft tires cover ages 4 through 20. The fixed plan uses softs for 34 laps at ages 0 through 33. Four of those laps fall below the observed minimum and 13 exceed the maximum. Across nominal test cases the rolling pace planner averages 8.64 laps above the maximum, compared with 11.09 for Q age. All policies depend on a linear extrapolation, and the precise pit recommendation is sensitive to wear outside the observed range. No evaluated strategy used hard tires in the nominal cohort. [Counts per race and training bounds](artifacts/wear_support.csv)

![Exposure to extrapolation at high tire ages](figures/wear_support.png)

## Sensitivity and historical transfer

![Safety-car stress tests and Singapore 2025 replay errors](figures/sensitivity_replay.png)

The three one-factor stress tests reuse the same 128 safety-car cases. The first two shift the SC pit penalty before noise and clipping by −8 or +8 seconds. The third adds half the fitted soft wear slope to latent wear before clipping. All policy forecasts remain frozen. The chosen perturbations explore sparse historical support for SC losses and soft wear. They are illustrative stress levels.

Increasing the SC penalty reversed Q age's mean gain to a 2.05-second loss. Rolling pace still saved 7.12 seconds. Faster soft wear increased its savings to 15.89 seconds against a fixed plan that runs 34 laps on soft tires.

The separate [Singapore 2025 replay](artifacts/historical.json) uses recorded tire ages and stops, the frozen 2023 model and the same five-clean-lap driver offset as validation. The early-lap median is a constant prediction for subsequent laps.

| Evaluation | Sample | Mean absolute error (s) |
| --- | ---: | ---: |
| Later clean laps, zero-shot | 1,020 | 2.42 |
| Later clean laps, early median | 1,020 | 1.54 |
| Later clean laps, adjusted | 1,020 | 1.13 |
| Complete races, zero-shot | 9 drivers | 174.28 |
| Complete races, adjusted | 9 drivers | 58.06 |

The adjusted model overestimated all nine complete race times. Drivers share a single weekend with residual dampness at the start and no SC/VSC deployment. Historical replay therefore offers limited evidence about transfer under caution. Alternative stop choices are evaluated entirely in simulation. Linear wear, sparse pit samples and omitted traffic limit real-world interpretation. [Historical data audit](../02_data_audit/README.md)

## Reproduction

Use Python 3.12 with the [simulator dependencies](../03_race_simulator/requirements.txt), frozen training artifacts and the [OpenF1 comparison outputs](../02_data_audit/README.md). From the repository root run

```powershell
python 06_experiments/evaluate.py
python 06_experiments/analyze.py
python 06_experiments/learning_effect.py
python 06_experiments/wear_support.py
python 06_experiments/test_integrity.py
```

The first command generates 9,216 policy rollouts including stress cases and saves local race records and historical totals under `output/`. The second regenerates the comparison tables and figures. The third computes the initialization and phase contrasts. The fourth measures tire-age extrapolation from the clean 2023 data. The final command checks legal schedules, hidden future phases, TD targets, seed separation and pairing. The historical snapshot must match the frozen manifest.
