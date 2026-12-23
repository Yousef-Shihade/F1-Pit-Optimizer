# What does the agent learn from experience?

## Study index

The recommended reference is the three-lap, grouped-age dueling network at 24,000 episodes. The longer-history model is an alternative. Each study has its own comparison group. Positive savings mean faster races. The pit timing diagnosis explicitly reports costs instead.

| Research question | Results | Reproduction |
|---|---|---|
| How much training helps? | [Training duration](#extended-training) | [Budget guide](budget_reproduction.md) |
| Can longer history reduce late stops? | [Pace history](#longer-pace-history) | [History replay](#longer-pace-history) |
| Does the dueling architecture help? | [Dueling comparison](#dueling-double-dqn) | [Dueling guide](dueling_reproduction.md) |
| Does exact age generalize? | [Independent evaluation](#independent-final-evaluation) | [Matched runs](final_reproduction.md) |
| Why are pit stops late? | [Timing diagnosis](#predictable-wear-diagnosis) | [Timing validation](#pit-timing-validation) |
| How useful is measured pace? | [Pace inputs](#pace-aware-double-dqn) | [Protocol](pace_protocol.md) |
| Does tabular learning improve on initialization? | [Replication](#independent-training-replication) | [Design](replication_protocol.md) |
| How do cold starts, shaping and neural policies compare? | [Earlier comparison](#earlier-comparison-of-learning-methods) | [Baseline reproduction](#reproduce) |

See [frozen weights](frozen/README.md) for model families and checksum manifests. Start with the [root setup](../../README.md#installation). The name "final" in filenames refers to the independent age-encoding study. Later studies use disjoint test scenarios.

## Longer pace history

**Earlier stops reduced the predictable-wear loss by 57%.** On 1,024 fresh predictable-wear races, the extended network saved 1.62 seconds per race over the original (95% crossed interval +0.89 to +2.21). Five of six matched seeds improved. The fixed lap-28 strategy remained 1.24 seconds faster on average.

| Seconds saved against fixed | Predictable | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Original dueling 24k | -2.87 | +3.32 | +11.25 | +3.90 |
| Extended dueling 24k | -1.24 | +1.89 | +12.46 | +4.37 |
| Rolling pace planner | -1.56 | +0.30 | +11.51 | +3.42 |

![Paired estimates against original and fixed policies](history_effects.png)

**Decision.** Keep the three-lap policy as the default. The extended model saved 1.21 seconds in safety-car scenarios but lost 1.43 seconds in fast wear against the original, exceeding the [predefined](history_protocol.md) one-second tolerance. Its equal-mix improvement was 0.47 seconds (-0.10 to +1.09), so the overall advantage is uncertain. It saved 0.95 seconds over rolling pace (+0.54 to +1.39) on this cohort. Comparisons beyond predictable wear are exploratory.

**Behavior.** Under predictable wear the first stop moved from lap 33.44 to 30.77 and the frequency of beating fixed rose from 17.8% to 31.9%. Under fast wear the first stop moved from 21.30 to 19.04 and stops increased from 1.68 to 1.86. These observations describe the trade-off. They do not isolate the effect of any one feature.

![First stops and savings per seed](history_timing.png)

**Observation design.** Both networks retain the three-lap residual and availability flag. The extension adds the mean and population standard deviation of the last nine eligible residuals, the last three mean minus the earlier mean, and count divided by nine. Mean and trend are scaled by one half. Trend is zero until four samples exist. Only completed green non-pit laps enter history. Pit stops clear it. The policy never receives the scenario family or latent wear. Four new inputs add 256 first-layer weights initialized at zero to preserve initial scores.

**Design and verification.** Six new runs match the original dueling seeds 2101 through 2106, training histories, optimizer and 24,000-episode budget. The fixed control and rolling planner were evaluated alongside both networks on the same new scenarios. Compare within this table because previous studies used different cohorts. The existing 10,000-draw bootstrap resamples matched training pairs and scenarios within each family. Six seeds limit precision. All 43,008 recorded times reproduced from actions and cost arrays within 4e-12 seconds.

[Paired effects](history_effects.csv) | [Seed results](history_seeds.csv) | [Race records](history_races.csv.gz) | [Training](history_train.py) | [Evaluation](history_eval.py)

From this folder using the project environment, rebuild summaries and figures without training. To replay, use the remaining commands in a separate working copy. They replace extension results only.

```powershell
$python = "../.venv/Scripts/python.exe"
& $python -B history_eval.py analyze
& $python -B history_plots.py

# Optional frozen replay
foreach ($part in 0,1,2,3,4,"collect") {
    & $python -B history_eval.py $part
    if ($LASTEXITCODE) { throw "Replay failed" }
}
& $python -B history_plots.py
```

To retrain the extension, use the CPU PyTorch environment described in the [budget guide](budget_reproduction.md). Run these commands before the frozen replay, then run `& $python -B -m unittest test_history`. The original checkpoints remain separate.

```powershell
foreach ($seed in 2101..2106) {
    & $python -B history_train.py $seed
    if ($LASTEXITCODE) { throw "Training failed" }
}
& $python -B history_eval.py seal
```


## Extended training

**Dueling Double DQN at 24,000 episodes saved 4.42 seconds per race against fixed and 0.68 seconds against the rolling pace planner** on an equal mix of new simulated conditions. The primary comparison with its own 6,000-episode checkpoint was less conclusive. Four of six seeds improved, with a mean gain of 0.77 seconds and a paired 95% interval from -0.28 to +1.84.

### Learning curves and selection

Each architecture trained on six new matched histories. The same run continued through each checkpoint. After 4,800 episodes exploration stayed at 0.03. No agent observed the family label. These are greedy validation scores against fixed, in seconds per race.

| Architecture | 6,000 | 12,000 | 24,000 | 48,000 |
|---|---:|---:|---:|---:|
| Standard | 2.85 | 3.82 | 4.44 | **4.58** |
| Dueling | 3.55 | 3.36 | **4.61** | 4.46 |

Dueling improved by 1.25 seconds from 12k to 24k in the mean and improved in five of six runs. This triggered the [extension rule](budget_protocol.md) for both architectures. The final doubling added about 0.14 seconds for standard and lost about 0.15 for dueling. These sparse checkpoints suggest diminishing gains without establishing convergence. The [selected budgets](budget_selection.json) were locked using 128 validation cases per family before testing.

![Training curves by scenario and seed](budget_curves.png)

### Results on fresh test races

Each entry is mean time saved against fixed on the same 1,024 test races per family. Positive values indicate faster finishes. These results use different seeds and scenarios from the earlier studies.

| Strategy | Predictable wear | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Standard 6k | -3.70 | +0.02 | +12.74 | +3.02 |
| Standard 48k | -3.07 | +1.83 | +13.62 | +4.13 |
| Dueling 6k | -2.41 | +0.52 | +12.85 | +3.65 |
| Dueling 24k | -2.74 | +2.73 | +13.26 | +4.42 |
| Rolling pace | -1.61 | +0.18 | +12.64 | +3.73 |

![Pit timing during training and selected policy performance on test](budget_decisions.png)

**Where the gains came from.** Compared with its 6k checkpoint, dueling gained 2.21 seconds in fast wear, 0.41 under safety cars and lost 0.32 in predictable wear. In predictable wear the mean first stop moved from lap 30.23 to 33.25, further from the fixed lap 28. In fast wear, its win rate against fixed increased from 55% to 66%. The planner comparison favored dueling most in fast wear (+2.55 seconds). Against the planner it also gained 0.62 seconds under safety cars and lost 1.12 under predictable wear.

**Uncertainty.** The 95% crossed interval for dueling versus the planner was +0.24 to +1.12 seconds. Its advantage over standard 48k was 0.29 seconds (-0.43 to +0.92). The selected budgets differ, so this comparison mixes architecture and training duration. All contrasts except dueling 24k versus dueling 6k are descriptive, without multiplicity correction. Intervals account for scenario and seed variation conditional on the simulator and selected budgets. Six seed pairs limit precision. Different race frequencies can change the ranking.

**Verification.** Each of 12 runs completed 48,000 episodes. The 48 frozen checkpoints support replay without retraining. Reconstructing 19,200 validation and 79,872 test outcomes from saved decisions reproduced all elapsed times within 4e-12 seconds. Counts exclude repeated scoring of the same validation cases during the extension screen.

[Reproduction guide](budget_reproduction.md) | [All contrasts](budget_effects.csv) | [Test results by seed](budget_test_seeds.csv) | [Training](budget_train.py) | [Evaluation](budget_eval.py) | [Analysis](budget_analysis.py)


## Dueling Double DQN

**Dueling saved 3.55 seconds against fixed across an equal mix of races.** Its estimated advantage over standard Double DQN was 0.70 seconds (95% crossed bootstrap interval -0.31 to +1.84). The primary comparison remains inconclusive. Dueling won eight of twelve matched pairs. The largest pair improvement was 5.74 seconds and the largest loss was 2.68 seconds.

| Seconds saved against fixed | Predictable wear | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Standard Double DQN | -3.20 | -0.30 | +12.04 | +2.85 |
| Dueling Double DQN | -2.28 | +0.95 | +11.96 | +3.55 |
| Rolling pace planner | -1.44 | +0.24 | +12.97 | +3.92 |

![Matched dueling architecture comparison](dueling.png)

### Architecture and experiment

The standard network estimates four action scores directly. The dueling network predicts a shared scalar value and four action-specific advantages from the same 64 hidden features. It adds the value to each advantage, implementing $Q(s,a)=V(s)+A(s,a)$. The scalar output starts at zero. It adds 65 parameters. The absolute components can shift together in opposite directions without changing Q, so only combined action scores are interpreted. Double Q-learning still uses the online network for legal action selection and a separate target network for evaluation.

We reused the 12 frozen standard networks with grouped age and pace inputs. Each new dueling counterpart started with the same scores and shared the corresponding 6,000 training scenarios, optimizer, replay settings, reward and exploration schedule. Trajectories could diverge. Both architectures and two references faced the same 3,072 new test scenarios. The 10,000 crossed bootstrap draws preserve seed pairing and resample races within each family. This extension followed the earlier final evaluation and uses a different test block. Compare methods within this table.

### Pit decisions and limitations

Under predictable wear, the mean first stop moved from lap 31.07 to 29.90, closer to the fixed lap 28. Dueling still lost 2.28 seconds to fixed. Its predictable-wear gain over standard was 0.92 seconds (-0.82 to +2.84). Under fast wear it averaged 1.65 stops versus 1.52 for standard. Under safety cars, dueling beat fixed in 73.2% of runs. Neither neural policy stopped on consecutive laps. These observations describe behavior and cannot establish why an architecture changed a decision.

Dueling's overall interval against fixed was +2.44 to +4.45 seconds. Relative to rolling pace the estimated saving was -0.38 seconds (-1.48 to +0.49). These secondary results are descriptive. The fixed calibration and equal family weights limit real-world interpretation. All 79,872 elapsed times were independently reconstructed from saved actions to within 4e-12 seconds.

[Protocol](dueling_protocol.md) | [Reproduction](dueling_reproduction.md) | [Implementation](dueling.py) | [All effects](dueling_effects.csv) | [Seed results](dueling_seeds.csv)

## Independent final evaluation

**Both pace-aware networks saved time against fixed across an equal mix of scenarios. The validation advantage of exact age did not replicate.** Each of 12 new seed pairs shared initial weights and training scenarios. Each policy trained for 6,000 races. Neither representation was tuned on the final cases.

| Mean seconds saved against fixed | Predictable | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Exact-age pace DQN | -3.38 | +0.88 | +10.75 | +2.75 |
| Binned pace DQN | -3.00 | -0.26 | +11.68 | +2.81 |
| Rolling pace | -1.47 | +0.11 | +11.70 | +3.45 |

![Final comparison across strategies](final_comparison.png)

**Primary result.** Exact age saved -0.055 seconds relative to bins (95% crossed interval -1.17 to +1.04). Exact age won five of twelve paired runs on the equal mix. The safety-car contrast was -0.93 seconds (-2.06 to +0.03). The interval extends below the planned -1 second margin, so a larger loss remains possible. The fast-wear contrast of +1.14 seconds is exploratory. There was no adjustment for multiple comparisons.

![Within-pair results across training seeds](final_pairs.png)

**Benchmark interpretation.** The exact model saved 2.75 seconds (1.72 to 3.61) and the binned model saved 2.81 (1.87 to 3.72) on the equal mix. The rolling pace planner had the highest mean. Exact age trailed it by 0.70 seconds on average, with a savings interval of -1.71 to +0.14. Exact age beat fixed in 70.2% of safety-car runs but only 22.7% under predictable wear. Under predictable wear it averaged one stop on lap 32.47 versus lap 28 for fixed. These are simulator results. Equal family weights are an experimental choice, and the safety-car family also varies tire wear. The intervals exclude fitted simulator uncertainty.

**Verification.** The 3,072 fresh scenarios each have 36 policy outcomes, including 24 independently trained networks in 12 matched pairs and 12 reference policies. All 110,592 times were reconstructed from saved actions and additive costs with maximum absolute error below 4e-12 seconds. The validation study below remains a record of selection. Use this section for generalization claims.

[Locked plan](final_protocol.md) | [Reproduction and methods](final_reproduction.md) | [All effects](final_effects.csv) | [Seed results](final_seeds.csv) | [Race actions](final_races.csv.gz)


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

## Pit timing validation

**Candidate for independent testing: exact tire age at 6,000 episodes.** Replacing the three-lap age bin with completed laps divided by 62 reduced predictable-wear losses and gave the highest equal-family mean. All four settings used the same 128 new validation races per family and three training seeds. All original 6,000-episode network weights reproduced exactly. This comparison leaves previous test results intact.

| Seconds saved against fixed | Predictable | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Binned 6k | -9.06 | -1.69 | +12.17 | +0.47 |
| Binned 9k | -2.97 | -0.04 | +12.36 | +3.11 |
| Exact 6k | -3.35 | +1.19 | +14.13 | +3.99 |
| Exact 9k | -2.67 | +0.71 | +12.48 | +3.51 |

![Q preferences and paired validation outcomes](timing.png)

At lap 28 on a forced medium stint, the average estimated advantage of staying out over the best legal stop fell from 5.12 to 3.66 seconds with exact age at 6k. These scaled Q differences describe network preferences under its training mixture. They are not measured savings or proof of a specific learning error. The initial stint age is already inferable from lap count. The new encoding makes the relationship easier to represent and distinguishes ages after stops.

On predictable wear, mean first stops moved from lap 37.19 to 32.43. The 6k exact policy improved by 5.70 seconds against the control (paired 95% interval 5.08 to 6.34). Seed 29 lost slightly more than before. The equal-family improvement was 3.51 seconds (2.98 to 4.08). All three alternatives passed the [screen](timing_protocol.md). Exact 9k was strongest on predictable wear but gave up average savings in both other families compared with exact 6k.

Intervals resample matched cases within families 10,000 times, conditional on three training seeds. Selection used these cases. The [independent comparison](#independent-final-evaluation) tested this selection on new runs and scenarios. The previous 7.83-second loss used a different cohort.

[Effects](timing_effects.csv) | [Seed results](timing_seeds.csv) | [Race records](timing_races.csv.gz) | [Q margins](timing_q.csv.gz)

Run from this folder with the study environment. The first command rebuilds the plot and tables from saved records. Full training requires CPU PyTorch as described below. The evaluation checks exact weight equality for the original controls, which may fail across different numerical environments.

```powershell
$python = "../.venv/Scripts/python.exe"
& $python timing_results.py
& $python -m unittest test_timing
foreach ($kind in "bins","exact") {
    foreach ($seed in 17,29,43) {
        & $python timing.py $kind $seed
        if ($LASTEXITCODE) { throw "Training failed" }
    }
}
& $python timing_results.py --evaluate
```

## Predictable wear diagnosis

Here positive costs mean **seconds slower** than the fixed lap-28 stop. This exploratory replay uses the same 256 predictable-wear cases as the pace comparison. All 768 DQN schedules and all planner schedules used one medium-to-soft change. The DQN stopped after lap 28 in 80.7% of runs.

| Policy | Mean pit lap | Median | Range | Extra seconds | Extra seconds with residual zeroed |
|---|---:|---:|---:|---:|---:|
| DQN 17 | 43.65 | 44 | 32-51 | 15.13 | 16.99 |
| DQN 29 | 29.77 | 30 | 20-43 | 1.03 | 1.53 |
| DQN 43 | 35.25 | 34 | 20-53 | 7.34 | 20.78 |
| Rolling pace | 31.17 | 31 | 25-37 | 1.43 | 3.90 |

![Timing cost and distribution of observed stops](wear_diagnosis.png)

**Accounting for 7.833 seconds.** Shared green-lap noise and start losses cancel. Repricing each observed schedule at nominal pace attributes 7.787 seconds to timing and zero to compound choice. The remaining 0.046 seconds come from sampling different pit losses at different laps. There were no extra stops. The script checks this identity for every replay and verifies elapsed times against the saved evaluation records.

For a stint of length n the age cost is the wear rate times n(n-1)/2. The two-stint cost is therefore quadratic in pit lap. Evaluating this curve at each seed's mean stop instead of lap 28 accounts for 6.424 seconds. Within-seed spread accounts for 1.363 seconds, exactly half the sum of the two wear slopes times the average within-seed population variance. Lap 26 minimizes nominal time for this specific one-stop compound sequence. The benchmark remains lap 28. The fitted soft slope extrapolates beyond historical support on long stints.

**Noise check.** Setting only the observed residual to zero while preserving the history flag and realized costs increased mean DQN loss to 13.10 seconds. In this family the residual reflects noise. It sometimes triggers earlier stops that help a late policy. This intervention cannot predict the result of retraining with filtered inputs. The priority is to investigate why the network values staying out so highly near the nominal stop window.

From this folder run `python diagnose_wear.py` for a frozen replay or `python diagnose_wear.py --plot-only` for the [saved decisions](wear_diagnosis.csv). No training is required.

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
