# F1 Pit Optimizer

**Final project for Introduction to Reinforcement Learning**

University of Haifa · Department of Information Systems · Academic Year 2026–2027

**Project team** · Yousef Shihade · Jwan Khateeb · Andre Sabbah

[Read the final report (PDF)](Report/Report.pdf)  [View the presentation (PDF)](Presentation/F1_Pit_Optimizer_Final.pdf)

This project evaluates adaptive Formula 1 pit-stop decisions under uncertain tire degradation and safety-car periods. The experimental environment models one controlled car at the Singapore Grand Prix in dry conditions.

## Interactive race dashboard

[Open the dashboard guide](dashboard/README.md) to run a live simulation and follow the car around Singapore. Track tire age, safety car periods and pit decisions lap by lap. To compare four strategies across 3,072 saved races, open `dashboard/index.html` locally and choose **Study replay**. Replay works offline without Python.

## What does the agent save?

A driver starts on medium tires. At the beginning of each lap, the strategy decides whether to stay out or change tires at lap end. The fixed plan switches to soft tires after lap 28. The learned strategy sees tire inventory, track phase and recent pace, while future cautions and actual degradation remain hidden.

In the [training-duration experiment](06_experiments/learning_study/README.md#extended-training), pace-aware Dueling Double DQN trained for 24,000 episodes saved **4.42 seconds per simulated race** against the fixed plan (95% interval 3.90 to 4.92). The test used six training seeds and 1,024 fresh races per family. Positive values mean a faster finish. The equal mix weights each family by one third.

| Seconds saved against fixed | Predictable wear | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Rolling pace planner | -1.61 | +0.18 | +12.64 | +3.73 |
| Standard Double DQN, 48k | -3.07 | +1.83 | +13.62 | +4.13 |
| Dueling Double DQN, 24k | -2.74 | +2.73 | +13.26 | +4.42 |

![Validation pit timing and independent test estimates](06_experiments/learning_study/budget_decisions.png)

The primary estimate for extending dueling training from 6k to 24k was +0.77 seconds (95% interval -0.28 to +1.84), leaving the incremental gain uncertain. The secondary comparison with rolling pace favored dueling by 0.68 seconds (0.24 to 1.12). The simulator models a single car. These results depend on the calibrated tire model and mix of conditions.

A [separate history experiment](06_experiments/learning_study/README.md#longer-pace-history) reduced the predictable-wear loss by 57% but cost 1.43 seconds in fast wear relative to its matched control. The three-lap model remains the reference. Compare strategies within each study because the test races differ.

## Architecture

```mermaid
flowchart TD
    A["OpenF1 timing and stint data"] --> B["Singapore 2023 calibration"]
    B --> C["Gymnasium race simulator"]
    D["Seeded wear, cautions and noise"] --> C
    C -->|"Lap observation and legal actions"| E["Strategy"]
    E -->|"Stay out or pit for a compound"| C
    F["Fixed schedule and rolling planners"] --> E
    G["Tabular Q-learning and Double DQN"] --> E
    C -->|"Elapsed time and stop history"| H["Paired strategy evaluation"]
    C -->|"Lap cost and next observation"| G
    B --> I["Historical checks"]
    J["2024 validation and 2025 replay"] --> I
    H --> K["Time savings, uncertainty and pit behavior"]
```

During training, learners update after each transition or replay batch. During evaluation, policies stay frozen and face the same simulated race conditions. Historical replay checks the timing model independently of the policy comparison.

## Installation

Use Python 3.12. The [root requirements](requirements.txt) include PyTorch for neural training and tests. For a full installation, run `python -m pip install -r requirements.txt` inside an activated virtual environment. The [learning study](06_experiments/learning_study/README.md#reproduce) also documents a CPU-only PyTorch installation.

## Run the original frozen policies

From the repository root in an isolated Python 3.12 environment, the following commands reproduce the simulated comparisons using the saved model and policy tables. This path needs no historical downloads or retraining.

```powershell
# Lightweight installation for offline evaluation
py -3.12 -m venv 06_experiments/.venv
$python = ".\06_experiments\.venv\Scripts\python.exe"
& $python -m pip install -r 03_race_simulator/requirements.txt
& $python 06_experiments/evaluate.py --simulation-only
& $python 06_experiments/analyze.py --simulation-only
& $python 06_experiments/learning_effect.py
& $python 06_experiments/test_integrity.py
& $python 06_experiments/learning_study/compare.py --verify-frozen
```

## Reproduce the headline results

From the root, use the same lightweight environment to regenerate the tables and plots from saved race records. Run in a separate copy to keep the reference files unchanged.

```powershell
& $python -B 06_experiments/learning_study/budget_analysis.py
& $python -B 06_experiments/learning_study/history_eval.py analyze
& $python -B 06_experiments/learning_study/history_plots.py
```

For full replay or training, see the [budget guide](06_experiments/learning_study/budget_reproduction.md) and [study index](06_experiments/learning_study/README.md). The scripts above summarize stored outcomes. The guides also show how to generate the trajectories from the networks.

## Reading guide

- Start with the problem specification to understand what information the agent receives and how lap-end pit decisions affect race time.
- Read the simulator and baseline sections to understand how the historical data becomes a race model and how dynamic programming generates a reference policy.
- Read the training section for the learning algorithm, hyperparameter experiments and checkpoint selection.
- Compare [tabular policies and their initialization](06_experiments/README.md) to measure the contribution of Q-learning.
- See the [neural experiments](06_experiments/learning_study/README.md) for Double DQN, training duration and longer pace history. The [final report](Report/Report.pdf) discusses the results and limitations on pages 13–17.

All stages contain their methodology, outputs and limitations. The artifacts and figures preserve the completed experiments. Raw OpenF1 snapshots and the original study's detailed race records are local data under ignored output directories.

## Repository structure

| Stage | Folder | Output |
| --- | --- | --- |
| 1. Define the problem | [Race problem specification](01_problem_definition/README.md) | Decision timing, agent observations, legal actions, and reward |
| 2. Audit the data | [Data audit and circuit selection](02_data_audit/README.md) | 15 OpenF1 weekends audited, Singapore selected, and chronological splits recorded |
| 3. Race simulation | [Simulation and calibration](03_race_simulator/README.md) | Calibrated pace and pit models, independent 2024 validation, and verified Gymnasium environment |
| 4. Implement baselines | [Pit strategy benchmarks](04_baselines/README.md) | Exact DP verification, fixed schedule, and rolling age and pace planners evaluated on paired validation scenarios |
| 5. Train the RL agent | [Reinforcement learning policies](05_rl_training/README.md) | Verified tabular Q-learning, six runs with three matched seeds, selected policies, and paired validation |
| 6. Evaluate the strategies | [Held-out evaluation](06_experiments/README.md) | Paired test comparisons, stress tests and Singapore 2025 replay |
| 7. Final report | [Report](Report/) | [19-page final report (PDF)](Report/Report.pdf) |
| 8. Extension after the report | [PPO agent](08_ppo/README.md) | Masked PPO trained at the matched 6,000-race budget. It did not beat the fixed schedule or the matched Double DQN, and it is not part of the final report |

## Data acquisition

The [race split manifest](02_data_audit/race_split.json) fixes Singapore 2023 for model fitting, 2024 for validation, and 2025 for historical replay. We evaluated alternative pit strategies on separate simulated races. The circuit comparison checked training compound coverage, dry-compound and rainfall evidence, and time-stamped safety-car evidence.

## Simulator results

The robust lap-pace model fitted on 2023 has an MAE of 0.661 seconds. Independent 2024 later-lap validation reaches 0.755 seconds MAE after a causal driver-specific pace offset, compared with 1.088 seconds for an early-lap median benchmark. Phase-specific pit penalties and their uncertainty are estimated from historical timing. The [simulation documentation](03_race_simulator/README.md) contains methodology, validation figures, parameter artifacts, the action interface, and reproducible checks.

## Original planner validation

Dynamic programming agrees with exhaustive search over 450 legal six-lap schedules and reproduces the optimal predicted time in a deterministic 62-lap race. The training-derived fixed strategy pits at the end of lap 28 for soft tires. Three reference policies are evaluated on 192 paired, independently seeded synthetic validation races.

| Validation family | Rolling age savings (s) | Rolling pace savings (s) |
| --- | ---: | ---: |
| Predictable wear | −0.40 | −2.36 |
| Fast wear | −0.03 | −0.06 |
| Safety car | +2.82 | +8.28 |

Positive savings indicate lower mean race time relative to the fixed schedule. In safety-car scenarios, the rolling pace variant's paired 95% bootstrap interval is [4.25, 12.25] seconds. The [benchmark documentation](04_baselines/README.md) records the protocol, strategy information boundaries, paired uncertainty, and limitations. These are synthetic validation results, and the [held-out results](06_experiments/README.md) use independent cases.

![Paired validation savings against the fixed pit schedule](04_baselines/figures/baseline_comparison.png)

## Original tabular validation

A cold-start tabular Q-learning agent reproduces the exact deterministic six-lap optimum (724.605842 seconds). For the full race, two model-initialized Q-learning variants use masked epsilon-greedy training and policy-invariant reward shaping. A 16-trial hyperparameter grid selects a shared learning rate of 0.05 and three-lap age bins. Each variant is then trained for 6,000 episodes under three independent seeds, yielding 36,000 full simulated training races following the 48,000 tuning episodes. The age-plus-pace comparison investigates the effect of additional completed-lap pace information.

| Validation family | Q-learning age savings (s) | Q-learning pace savings (s) |
| --- | ---: | ---: |
| Predictable wear | −0.78 | −0.62 |
| Fast wear | +0.01 | −0.27 |
| Safety car | +3.04 | +1.39 |

The age-only learned policy saves 3.04 seconds relative to the fixed schedule during safety-car validation races (95% bootstrap CI [−0.66, 6.90]), improving the common untrained prior by 1.90 seconds in that family. The pace-aware variant selects an earlier checkpoint and often relies on its model-informed prior. At a matched 6,000-episode budget, it saves 2.97 seconds in safety-car cases. The rolling pace planner remains the strongest safety-car benchmark. The [training documentation](05_rl_training/README.md) presents checkpoint selection, uncertainty, seed variation, and the limitations of the discrete representation. Both validation-selected and matched-budget policy artifacts are retained for held-out testing.

![Learning and benchmark comparison on paired validation scenarios](05_rl_training/figures/validation_comparison.png)

## Reproduce the simulator and policy experiments

For a rebuild of the original study in an isolated Python 3.12 environment, start in the repository root. The first data collection requires internet access. Compare downloaded session hashes against the frozen manifest before interpreting differences. The scripts regenerate artifacts in place, so use a separate working copy to preserve the reference files.

```powershell
python -m pip install -r 03_race_simulator/requirements.txt
python 02_data_audit/fetch_candidate_races.py
python 02_data_audit/compare_circuits.py
python 03_race_simulator/calibrate.py
python 03_race_simulator/verify_simulator.py
python 04_baselines/benchmark_baselines.py
python 05_rl_training/tune_agents.py
python 05_rl_training/train_agents.py
python 05_rl_training/exploration_check.py
python 06_experiments/evaluate.py
python 06_experiments/analyze.py
python 06_experiments/wear_support.py
python 06_experiments/learning_effect.py
python 06_experiments/test_integrity.py
```

For the additional tabular controls and neural experiments, follow the [follow-up run instructions](06_experiments/learning_study/README.md#reproduce). These include the CPU PyTorch dependency and the validation grid.

For historical model fitting, follow the [data acquisition and screening instructions](02_data_audit/README.md) and [calibration instructions](03_race_simulator/README.md).

## Original tabular test results

Across 128 simulated safety-car races, the age-only Q learner saved 2.98 seconds on average against the fixed schedule (95% paired interval [0.47, 5.48]). The rolling pace planner saved 12.33 seconds [8.98, 15.72]. Increasing simulated safety-car pit losses by eight seconds reversed the Q learner's advantage. The 2025 historical replay produced a mean absolute error of 58.06 seconds across nine complete races after early pace adjustment. See the [test protocol, reproduction commands and limitations](06_experiments/README.md).

![Held-out results by scenario family](06_experiments/figures/test_gains.png)

## Technical verification

With the full dependencies installed, run the offline checks from the repository root.

```powershell
& $python -m pip install -r requirements.txt
& $python -B verify_project.py
```

The verifier checks the calibrated model, policy manifests and budget selection input, then runs both test suites. Tests include legal decisions, hidden future events, masked targets, matched scenarios, checkpoint continuation and independent reconstruction of elapsed times from saved pit actions.

## License

The project code is available under the [MIT License](LICENSE). Third-party data and dependencies remain subject to their respective terms.
