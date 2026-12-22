# What does the agent learn from experience?

## Pace-aware Double DQN

On 256 fresh safety-car races the pace network saved **16.20 seconds against its matched age control** (95% paired interval 13.83 to 18.62). It saved 10.12 seconds against fixed. Under predictable wear, fixed was faster by 7.83 seconds. This is an information comparison within Double DQN, separate from the tabular training replication below.

| Seconds saved against fixed | Predictable | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Original Double DQN | -6.39 | -6.31 | -34.36 | -15.68 |
| Matched age control | -11.58 | -4.07 | -6.08 | -7.24 |
| Pace Double DQN | -7.83 | -0.66 | +10.12 | +0.54 |
| Rolling pace planner | -1.43 | +0.35 | +11.19 | +3.37 |

![Paired pace gains and safety-car stops](pace.png)

**What changed?** Both new networks have 16 inputs. The final two contain the mean pace residual from up to three completed green non-pit laps in the current stint, divided by two, and a history indicator. The age control receives zeros in both positions. The inputs reset after a stop. Each pair starts with identical weights and sees the same training scenarios and exploration schedule. Decisions and replay trajectories can diverge.

Both networks use the validation-informed Adam rate 0.0003 and copy the target every 250 updates. The adjusted reward adds the nominal fresh-medium lap time at the current phase and the first-lap start cost when applicable, then divides by 30. This removes a common slowdown from the learning target. For a given scenario the reference sum is independent of the actions. With 62 laps and discount one, the difference in adjusted returns equals the difference in seconds saved divided by 30. No extra stop penalty was introduced.

**Pit behavior.** In safety-car cases the original network averaged 2.93 stops, the matched age control 1.95 and the pace network 1.09. The original stopped on consecutive laps in 71.5% of runs. Neither new network did so in this family. Several training settings changed from the original network, so this reduction cannot be attributed to pace alone.

**Uncertainty.** The 8,448 rollouts cover 11 policies including training seeds on 768 matched scenarios. Each of the three pace seeds beat fixed in safety-car races (+8.75, +10.86 and +10.75 seconds). The equal-family gain over fixed was +0.54 seconds with a 95% interval of -0.17 to +1.27. The 10,000 paired bootstrap draws resample scenarios within family after averaging seeds. These intervals condition on three trained pairs and a shared simulator. They exclude retraining and calibration uncertainty. The safety-car family also includes variable wear, so this contrast does not isolate cautions.

[Plan](pace_protocol.md) | [Paired effects](pace_effects.csv) | [Seed breakdown](pace_seeds.csv) | [Race records](pace_races.csv.gz)

From this directory with the root environment, run the first command after setting the Python path to regenerate summaries and the plot. The second replays frozen networks without PyTorch. Both write results in place. For retraining install CPU PyTorch as described below and use a separate working copy.

```powershell
$python = "../.venv/Scripts/python.exe"
& $python pace_results.py
& $python pace_results.py --evaluate

# Optional CPU training
foreach ($kind in "age","pace") {
    foreach ($seed in 17,29,43) {
        & $python pace.py $kind $seed
        if ($LASTEXITCODE) { throw "Training failed" }
    }
}
& $python pace_results.py --retrained
& $python -m unittest test_pace
```

## Independent training replication

**Training did not reliably improve the model-initialized policy.** The two earlier positive estimates used the same three agents. The [replication plan](replication_protocol.md) fixed the comparison before training twelve new agents. Each used a separate 6,000-race training history and exploration seed. All shared the same calibrated model and planning prior. The reference was the greedy initialized policy before any updates.

| Scenario | Cases | Seconds saved by training | 95% interval | Changed pit schedules |
|---|---:|---:|---:|---:|
| Safety car (primary) | 2,048 | -0.031 | -0.290 to +0.237 | 49.2% |
| Predictable wear | 512 | +0.132 | -0.059 to +0.334 | 75.0% |
| Fast wear | 512 | +0.020 | -0.145 to +0.199 | 75.0% |
| Equal family weights | 3,072 | +0.041 | -0.068 to +0.155 | 66.4% |

![Training contribution and variation across independent agents](replication.png)

Five of twelve agents improved on average in safety-car races. Their mean gains ranged from -0.49 to +0.83 seconds. The policy changed pit timing or compound choices in nearly half of the safety-car comparisons. Changes sometimes helped and sometimes hurt. This study measures additional training value beyond the model prior. It does not test savings against a fixed schedule.

A crossed bootstrap independently samples runs and cases with replacement. Each draw pairs all agents on the same sampled cases and uses the same sampled runs across families. The intervals use the 2.5th and 97.5th percentiles across 10,000 draws. Twelve runs limit precision. Uncertainty in the calibration and the prior remains outside the intervals.

**Exploratory check.** On the same 2,048 safety-car scenarios, the original three agents averaged +0.11 seconds over initialization, down from +0.59 and +0.61 on the smaller cohorts. Their individual means were -0.08, +0.37 and +0.04. Both scenario sampling and training variability matter. Keep this replay separate from the planned estimate.

[Race records](replication.csv.gz) | [Effects](replication_effects.csv) | [Run means](replication_seeds.csv) | [Original replay](original_replay.csv.gz)

From this folder with the root Python environment, run the first two commands to reproduce the figure and checks. The remaining commands retrain and replace the replication tables locally. Seed zero evaluates the untrained policy.

```powershell
$python = "../.venv/Scripts/python.exe"
& $python replication_results.py
& $python -m unittest test_replication
& $python replicate.py 0 701 702 703 704 705 706 707 708 709 710 711 712
if ($LASTEXITCODE) { throw "Replication failed" }
& $python replication_results.py --collect
& $python original_replay.py
```

## Earlier comparison of learning methods

The original safety-car result raised a question. How much time did training save beyond the policy that the model supplied on day one? This follow-up uses 384 fresh simulated races and keeps the original results intact. See the [evaluation protocol](protocol.md).

**Training saved an estimated 0.61 seconds per safety-car race** over the initial policy (paired 95% interval from -0.23 to +1.56). The direction agrees with the earlier +0.59 seconds. Both estimates allow a small loss. The same trained policies appear in both studies, so the second cohort tests scenario variability only.

## Seconds saved against the fixed strategy

Positive numbers mean a faster race. Each column averages 128 matched scenarios. The final column weights the three families equally.

| Strategy | Predictable | Fast wear | Safety car | Overall |
|---|---:|---:|---:|---:|
| Zero-start Q | -39.37 | -47.37 | -40.84 | -42.53 |
| Zero-start Q with shaping | -0.21 | -0.02 | -30.76 | -10.33 |
| Double DQN | -6.36 | -6.51 | -35.24 | -16.04 |
| Initial model policy | -0.34 | +0.28 | +3.31 | +1.08 |
| Model Q after training | -0.44 | +0.17 | +3.92 | +1.22 |
| Rolling age planner | -0.34 | +0.28 | +3.76 | +1.23 |
| Rolling pace planner | -1.77 | +0.25 | +11.33 | +3.27 |

![Paired savings and bootstrap intervals](savings.png)

## Which parts helped?

- **Reward shaping** improved zero-start Q by 32.20 seconds overall. It nearly matched the fixed schedule in the two families without safety cars.
- **Initial action values** improved the shaped learner by 34.68 seconds in safety-car races (30.59 to 38.81). The model also supplies values for unseen states at deployment. This comparison includes that fallback and changes to exploration trajectories.
- **Further training** improved the model policy by 0.14 seconds overall (-0.15 to +0.46). Model Q and rolling age were close, with an estimated difference of -0.015 seconds (-0.33 to +0.29).
- **Neural approximation** with replay improved on cold Q by 26.49 seconds overall, yet lost 16.04 seconds against fixed. Replay, optimization and representation all changed together. One network configuration was used for held-out testing.
- **Recent pace** is extra information. The rolling pace planner achieved the largest average saving but lost time under predictable wear. Its advantage over age-only Q cannot be attributed solely to planning.

## What happened on track?

Double DQN averaged 2.95 stops in safety-car races compared with 1.39 for model Q. Across its three seeds the median first stop ranged from lap 14 to lap 20. Seed 29 averaged 3.93 stops and lost 60.78 seconds. Seed 43 averaged 2.00 stops and lost 12.77 seconds. The extra stops are a plausible source of loss. Timing, compound choice and wear also affect elapsed time.

![Stop counts across seeds](frequency.png)

![First-stop distributions](stops.png)

## Experiment design

Each learned strategy received the same budget of 372,000 transitions per seed, matching the original training scenarios and exploration schedule. The existing 6,000-episode age tables were reused with their integrity checks. The nine new runs cover 54,000 episodes. No policy was selected using this test cohort.

All learners use the same public age encoder, legal actions and undiscounted return. The table uses the original decaying learning rate starting at 0.05. Cold Q adds 100 seconds to each reward. Every race lasts 62 laps so this constant preserves the ranking. Double DQN divides that adjusted reward by 30. The shaped table starts at zero and uses the [existing potential transformation](../../05_rl_training/README.md). Model Q also initializes action values from the planner.

Double DQN encodes time, age bin, inventory, compound, used compounds and phase as 14 inputs. Two hidden layers predict four action values. The online network selects the best legal next action and the target network evaluates it. Terminal transitions have zero continuation value. Training uses a 65,536-transition buffer, smooth L1 loss and gradient norm clipping at 10. See [network.py](network.py) and the [protocol](protocol.md) for settings.

The 6,144 rollouts comprise 16 policies including seed variants on 384 races. The bootstrap resamples paired cases within family after averaging training seeds. It does not measure variability from retraining, simulator calibration or the real-world frequency of each scenario. Secondary comparisons have no multiplicity correction. These results apply to the Singapore simulator and this training budget.

## Why Double DQN?

Many discretized observations are rare. A network can share information between similar observations, while a table estimates each row separately. With up to four discrete choices per lap, the maximum estimated value can favor actions with noisy optimistic estimates. Following [van Hasselt, Guez and Silver](https://arxiv.org/abs/1509.06461), the online network picks a legal action and a separate target network scores it. The intervention addresses a possible source of error. This experiment does not measure overestimation directly.

## How sensitive was Double DQN?

After the held-out comparison, a separate validation study varied the Adam step size and the number of optimizer updates between target copies. A smaller step can moderate noisy gradients. More frequent copies reduce target lag but change the regression target sooner. Each setting used the same training scenarios and three seeds. We scored 24 checkpoints on 192 validation races (64 per family, replicates 20000 through 20063), reusing the original configuration's checkpoints. The nine additional runs required 27,000 training races.

| Learning rate | Copy interval | Savings after 1,000 races | Savings after 3,000 races |
|---:|---:|---:|---:|
| 0.0003 | 100 | -54.92 s | -15.03 s |
| 0.0003 | 250 | -66.46 s | -10.53 s |
| 0.0010 | 100 | -54.22 s | -31.72 s |
| 0.0010 | 250 | -70.07 s | -18.97 s |

The best mean at 3,000 races reduced the loss against fixed by 8.44 seconds compared with the original setting at the same budget. Its three seed means ranged from -18.27 to -2.72 seconds. All four settings improved with more training, yet all four still trailed fixed on average. This exploratory screen cannot establish a winner at 6,000 races or change the original test estimate.

![Validation sensitivity by seed and training budget](sensitivity.png)

[Validation means by family and seed](sensitivity.csv) | [Experiment code](sensitivity.py)

## Reproduce

Use the Python 3.12 environment from the [root guide](../../README.md). From the repository root, rebuild figures and the effect table from the included race records without PyTorch.

```powershell
Set-Location 06_experiments/learning_study
$python = "../.venv/Scripts/python.exe"
& $python compare.py --verify-frozen
& $python plots.py
& $python -c "import pandas as pd; from compare import summarize; summarize(pd.read_csv('races.csv.gz'))"
```

The verification command reads the [frozen policies](frozen/README.md) and checks every saved race without retraining. The sensitivity figure uses its own saved validation table.

For a complete CPU rerun, continue in the same directory. Training writes checkpoints to the ignored experiment output directory. Evaluation replaces the local study results. Floating-point differences across systems can affect neural training.

```powershell
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
foreach ($kind in "cold","shaped","dqn") {
    foreach ($seed in 17,29,43) {
        & $python study.py $kind $seed
        if ($LASTEXITCODE) { throw "Training failed" }
    }
}
& $python compare.py
foreach ($seed in 17,29,43) {
    & $python sensitivity.py --train $seed
    if ($LASTEXITCODE) { throw "Sensitivity training failed" }
}
& $python sensitivity.py
& $python plots.py
& $python -m unittest test_study
```

[Paired effects](effects.csv) | [Per-seed results](seeds.csv) | [Race records](races.csv.gz)
