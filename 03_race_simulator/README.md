# Race simulation and calibration

This module provides an interpretable, data-calibrated single-car simulator for the 62-lap Singapore Grand Prix. It estimates green-flag pace, tire degradation, neutralized running, and incremental pit-stop loss, then exposes the race through a Gymnasium environment for strategy evaluation.

## Data and fitting procedure

Parameters are fitted exclusively on Singapore 2023 (OpenF1 session 9165). Singapore 2024 is used for independent validation. The [frozen test session](../02_data_audit/race_split.json) is evaluated in the [held-out study](../06_experiments/README.md).

The pace screen excludes the opening lap, pit-in and pit-out laps, SC/VSC overlaps, and laps overlapping any recorded sector-yellow period. Sector times must be positive and sum to the recorded lap time within 0.1 seconds. This conservative screen retains 838 training laps (41 soft, 319 medium, and 478 hard). The race distance uses the maximum completed timed lap, excluding after-finish placeholder records.

### Green-flag pace model

An additive model estimates elapsed seconds for lap `t` and compound `c` at tire age `a`:

$$L(t,c,a,d)=b+\beta(t-1)+\delta_c+k_c a+u_d$$

Here, `b` is representative fresh-medium pace, `beta` captures the empirical race-progress effect, `delta` is a fresh-compound offset, `k` is the degradation rate, and `u` is a regularized driver intercept. The reference compound is medium. Robust nonlinear least squares with a soft-L1 residual loss (scale 1 second) limits the influence of traffic and remaining abnormal laps. The progress coefficient is constrained to be nonpositive, and all degradation coefficients are nonnegative. Driver intercepts are regularized with five pseudo-observations each.

| Parameter | Estimate |
| --- | ---: |
| Representative fresh-medium pace at lap one | 100.720 s |
| Race-progress coefficient | −0.0535 s/lap |
| Soft wear rate | 0.0394 s per tire lap |
| Medium wear rate | 0.0532 s per tire lap |
| Hard wear rate | 0.0259 s per tire lap |
| Robust lap-residual scale | 0.663 s |
| Robust between-stint slope variation | 0.0493 s/lap |

The coefficients describe observed race timing, including track evolution and driver management. They are not direct measurements of tire material loss or fuel mass. Soft-tire support is limited, and fitted wear curves are linear extrapolations outside the observed age ranges.

![Calibrated compound curves and 2024 lap prediction comparisons](figures/pace_calibration.png)

### Independent pace validation

| Evaluation | Sample | MAE (s) | RMSE (s) |
| --- | ---: | ---: | ---: |
| Singapore 2023 fit | 838 | 0.661 | 0.962 |
| Singapore 2024 zero-shot | 1,109 | 1.631 | 2.038 |
| 2024 later laps, zero-shot | 1,009 | 1.647 | 2.076 |
| 2024 later laps, constant early-lap median | 1,009 | 1.088 | 1.711 |
| 2024 later laps, pace model with causal offset | 1,009 | 0.755 | 1.486 |

The zero-shot model is about 1.46 seconds per lap too slow in 2024. A driver-specific additive adjustment based on the first five completed clean laps reduces MAE on subsequent laps. The early-lap median is a constant-pace benchmark with the same information. The comparison shows the contribution of the modeled race-progress and tire terms beyond a simple baseline adjustment. The original 2023 parameters are retained for strategy simulation.

### Safety-car pace and pit losses

Full-phase non-pit observations estimate a median ratio of actual to predicted green-flag time. The SC multiplier is 1.585 (4 observations) and the VSC multiplier is 1.384 (10 observations). For historical replay of partial-phase laps, combine phases through an inverse-speed, time-weighted approximation using their recorded overlap.

The incremental pit penalty is estimated from paired in/out laps with a verified stint change and a marked pit-out lap. Subtract the phase-adjusted predicted non-pit pace across both laps from their observed duration. The median excess is used as the strategy penalty and is charged once, at the end-of-lap stop. It includes the combined departure and rejoining effect of the two laps.

| Phase | Matched training pairs | Median extra seconds | Robust dispersion (s) |
| --- | ---: | ---: | ---: |
| Green | 3 | 31.20 | 1.74 |
| Safety car | 15 | 15.32 | 12.04 |
| Virtual safety car | 5 | 26.86 | 3.75 |

SC and VSC estimates are based on two event periods in one race. Mixed-phase pit pairs contain additional uncertainty because their recorded durations influence the overlap estimate. We retain their outliers in the diagnostics. In the 2024 validation race, the 23 green pit-pair estimates yield a median absolute error of 2.03 seconds after the causal pace offset and an MAE of 5.97 seconds, which is sensitive to a long-duration outlier.

### Historical race replay

Replay uses the actual recorded compound and tire age on each lap and applies the estimated pit penalty on the recorded stop. The seven complete 62-lap validation trajectories have a zero-shot absolute race-time MAE of 121.38 seconds. Using the causal early-lap offset reduces this to 39.87 seconds. The remaining positive bias and scarce SC observations bound the claims we can make about absolute race time. The [held-out analysis](../06_experiments/README.md) measures sensitivity to pit loss and soft wear.

![Pit pair estimates and complete validation-race replay errors](figures/pit_and_replay.png)

## Simulation interface

`RaceEnv` implements the Gymnasium `reset` and `step` API. The reward is the negative elapsed seconds for that lap and any stop, with an undiscounted finite horizon.

| Action | Behavior |
| --- | --- |
| 0 | Stay out |
| 1 | Stop for soft tires |
| 2 | Stop for medium tires |
| 3 | Stop for hard tires |

The decision is taken at lap start and the stop occurs at lap end. The environment records tire age on the old set for the current lap. New tires take effect on the next lap. Observations include lap count, compound, age, available sets, used compounds, and the current phase. The optional pace observation summarizes the last three completed green laps on the current stint, with a separate indicator for unavailable history.

The dry-finish action mask enforces the use of two distinct compounds, available inventory, and the feasibility of completing a legal strategy. In the default scenario each compound has two fresh sets, including the starting set. This inventory is an experimental assumption because race-specific remaining sets from qualifying and practice are unavailable. The selected 2023 mandatory race specifications were C3 and C4. Since soft is the only other compound, using at least two distinct dry compounds also ensures the use of a mandatory race specification. See the [2023 FIA sporting regulations](https://api.fia.com/sites/default/files/fia_2023_formula_1_sporting_regulations_-_issue_6_-_2023-08-31.pdf) and [Singapore tire event notes](https://www.fia.com/sites/default/files/decision-document/2023%20Singapore%20Grand%20Prix%20-%20Event%20Notes%20-%20Pirelli%20Preview.pdf).

The three selected Singapore weekends use the C3, C4, and C5 nomination for hard, medium, and soft respectively. Identical compound labels across seasons do not establish identical physical behavior. [Pirelli 2023 nominations](https://press.pirelli.com/unchanged-nominations-for-singapore-japan-and-qatar--in-name-at-least/), [2024 preview](https://press.pirelli.com/a-new-fourth-drs-zone-in-singapore/), and [2025 preview](https://press.pirelli.com/managing-the-heat-under-the-lights-in-singapore/).

The environment uses lap-indexed SC/VSC periods supplied as scenario inputs and reveals only the current phase to the policy. Stochastic scenarios sample one wear deviation per compound per race, lap-time residual noise, and phase-specific pit noise. These are empirical sensitivity scales and synthetic distributional assumptions. Reusing the same scenario arrays provides paired conditions for comparing policies. Incidents, traffic, and precise physical SC progression are outside the single-car model.

`scenario_protocol.py` provides shared, immutable scenario inputs for predictable wear, fast wear, and safety-car periods. Training, validation, and final test seed namespaces are disjoint. `race_model.feasible_actions` provides the common legal action set for simulation and dynamic programming. The [baseline benchmark](../04_baselines/README.md) documents the cohort definitions and verifies the known-cost planner against exhaustive enumeration and a full-race replay.

## Verification and example

Gymnasium interface checks, deterministic seed reproduction, accounting, tire-age reset, inventory, illegal-action rejection, and finish legality are covered by `verify_simulator.py`. Sixteen additional masked random races check that every episode can finish with a legal strategy and consistent time accounting.

The example below compares two illustrative medium-to-hard schedules on identical deterministic SC/VSC windows. Stopping on lap 21 rather than lap 30 saves 10.19 modeled seconds in this scenario. This is a simulation check demonstrating the interaction of tire age and stop timing. Learned policies and optimized baselines are evaluated separately.

![Identical simulated race with two one-stop schedules](figures/simulator_example.png)

## Reproduction

Python 3.12 was used with the pinned versions in `requirements.txt`. Starting in the project root, generate the [data audit outputs](../02_data_audit/README.md), then run the following in the same isolated Python environment.

```powershell
python -m pip install -r 03_race_simulator/requirements.txt
python 03_race_simulator/calibrate.py
python 03_race_simulator/verify_simulator.py
```

| File | Contents |
| --- | --- |
| `calibrate.py` | Lap screening, robust fitting, pit and caution estimates, validation replay |
| `race_model.py` | Serializable parameter representation, green pace calculation, and shared legal-action rules |
| `race_env.py` | Gymnasium environment, legal-action masks, and shared race scenarios |
| `scenario_protocol.py` | Seeded training, validation, and test cohorts for strategy experiments |
| `artifacts/model.json` | Frozen parameters fitted on the training session |
| `artifacts/metrics.json` | Training and independent validation diagnostics |
| `artifacts/simulator_check.json` | Deterministic simulation results |
| `figures/` | Calibration, validation, and example figures |
| `output/` | Detailed pair and replay tables for local analysis |

## References

- [OpenF1 API](https://openf1.org/docs/) for historical lap, tire, pit, and race-control records.
- [Heilmeier et al., *Virtual Strategy Engineer* (2020)](https://www.mdpi.com/2076-3417/10/21/7805) for race-simulation and pit-strategy methodology.
- [Official 2023 Singapore race result](https://www.formula1.com/en/racing/2023/singapore) for the 62-lap distance.
- [Gymnasium environment interface](https://gymnasium.farama.org/api/env/) for the simulation API.
