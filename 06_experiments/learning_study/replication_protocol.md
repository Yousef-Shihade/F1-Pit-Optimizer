# Independent training replication

Plan fixed before training or scoring. Primary estimand is the expected time saved by 6,000 episodes of age-only model-initialized Q-learning relative to its own untrained greedy policy on safety-car scenarios. Keep the existing model, training prior, encoder, alpha and epsilon schedule. No selection or tuning.

Train twelve agents with exploration seeds 701 through 712 and disjoint training replicates starting at 100000 + 2000 times the zero-based run index per family. Pair all agents and the initial policy on test replicates starting at 50000. Use 2,048 safety-car cases and 512 per other family. Secondary estimates include each other family and the equally weighted average.

Report the mean paired gain and percentile 95% interval from 10,000 crossed bootstrap draws. Resample training runs and cases independently, sharing the run draw across families and the case draw across policies. A primary lower bound above zero supports improvement under these simulation assumptions. Otherwise report uncertainty. No further sampling based on results. Report per-run estimates and the proportion of races with changed action sequences.
