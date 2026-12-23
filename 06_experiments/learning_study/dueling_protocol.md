# Dueling network extension

Locked before training. Lecture 10, pages 31-32, motivates the additive decomposition Q = V + A. Use two linear heads on the shared 64-unit representation. Initialize the scalar head to zero and copy the standard initialization for every other parameter. Use the slide's direct sum. The streams are not uniquely identifiable, so interpret the combined scores only.

Use all 12 grouped-age controls from the previous final experiment. Match seeds, training cases, exploration schedule, optimizer, rewards, replay and 6,000-episode budget. The chosen actions and resulting trajectories can diverge. No tuning or checkpoint selection. Evaluate on fresh test replicates 700000 through 701023 in each family.

Primary comparison is dueling savings over standard averaged equally across families. Require the lower endpoint of the paired crossed 95% interval to exceed zero for a positive claim. Compare with fixed and rolling pace descriptively. Inspect predictable wear, safety-car trade-offs, stops and training variability. Reuse the existing statistical evaluation. Preserve the earlier final study.
