# Adaptive Formula 1 Pit Strategy

We’re testing whether a learned pit strategy can reduce race time when tire wear or a safety car changes the value of stopping. The initial scope is one car, one circuit, and dry races.

## Project stages

| Stage | Folder | Output |
| --- | --- | --- |
| 1. Define the problem | [Race problem specification](01_problem_definition/README.md) | Decision timing, agent observations, legal actions, and reward |
| 2. Audit the data | [02_data_audit](02_data_audit/) | FastF1 ingestion, circuit coverage, lap and stint tables, and race-weekend splits |
| 3. Build the simulator | [03_race_simulator](03_race_simulator/) | Tire-wear and pit-loss models, race environment, and historical replay checks |
| 4. Implement baselines | [04_baselines](04_baselines/) | Fixed pit schedule, rolling planner, and exact solution for a simplified race |
| 5. Train the RL agent | [05_rl_training](05_rl_training/) | Tabular Q-learning, training settings, and policies with and without recent pace |
| 6. Evaluate the strategies | [06_experiments](06_experiments/) | Held-out comparisons, paired race-time differences, and figures |
| 7. Prepare the submission | [07_report](07_report/) | Report draft and reproducibility instructions. Presentation material comes after the results. |

The [course guidelines](GuideLine/) and [team project brief](WorkPlan/) are in their existing folders.

## Data acquisition

Start with a FastF1 coverage audit before choosing the circuit or downloading a full set of races. Use race sessions and check lap times, tire compounds, tire age, pit entry and exit, and track status. Once we choose a circuit, record which race weekends will be used for fitting, validation, and final evaluation.
