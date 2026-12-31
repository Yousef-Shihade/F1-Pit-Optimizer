# PPO agent (extension)

An on-policy actor-critic learner added next to the Double DQN agents. It uses
the same simulator, 16 features (including the three-lap pace residual), phase-adjusted
reward and training scenarios as the pace-aware Double DQN, so the learners differ only
in the algorithm.

| Part | Choice |
|---|---|
| Actor and critic | Separate 16-64-64 networks (4 action logits, 1 value) |
| Illegal actions | Masked out of the softmax, so they have probability 0 |
| Advantage | GAE, gamma = 1, lambda = 0.95. The race really ends, so the last step does not bootstrap |
| Update | Clip 0.2, 4 epochs, minibatch 256, Adam 3e-4, entropy bonus 0.01, 24 races per update |
| Budget | 6,000 training races (372,000 steps), the same as the matched Double DQN |
| Evaluation | Greedy over legal actions, NumPy only (no PyTorch needed) |

## Result

Test races from seed 600000, first 128 per family, four training seeds (1101-1104).
Seconds saved against the fixed schedule, with a 95% bootstrap interval over races.
Positive is faster.

| Strategy | Predictable wear | Fast wear | Safety car | Equal mix |
|---|---:|---:|---:|---:|
| Rolling pace planner | -1.49 | +0.83 | +10.49 | +3.28 |
| Double DQN, 6k (12 seeds) | -2.74 | -0.30 | +9.59 | +2.18 |
| **PPO, 6k (4 seeds)** | **-6.40** | **-0.77** | **+5.05** | **-0.71** |
| PPO interval | [-7.16, -5.66] | [-2.19, +0.63] | [+1.60, +8.61] | [-2.01, +0.64] |

PPO does not beat the fixed schedule overall at this budget, and it is worse than the
matched Double DQN in every family. It does react to safety cars (+5.05 s), but loses
the most under predictable wear, where the fixed schedule is already near-optimal.
The full table is in [ppo_test_effects.csv](ppo_test_effects.csv).

Limits of this comparison: four PPO seeds against twelve DQN seeds, 128 instead of 1,024
races per family, and intervals that resample races, not training seeds. One extra
setting (entropy bonus 0.05) was checked on validation races with two seeds: the equal
mix moved from +0.87 s to +1.01 s, within noise, so the pre-set 0.01 is reported. No other
tuning was done, so a better PPO configuration may exist.

## Run

```bash
python -m pip install -r requirements.txt
python 08_ppo/test_ppo.py
python 08_ppo/train_ppo.py 1101 1102 1103 1104        # about 8 minutes per seed on one CPU core
python 08_ppo/eval_ppo.py --races 128                  # writes ppo_test_effects.csv
```

Frozen policies are in [frozen/](frozen/). `test_ppo.py` checks action masking, the
advantage calculation, a full legal race, that an update changes the weights, and that
the NumPy actor matches the PyTorch actor.
