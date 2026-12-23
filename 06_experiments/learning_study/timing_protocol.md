# Pit timing validation plan

Exploratory development after the predictable-wear diagnosis. Evaluate the existing three-lap age encoding and continuous completed tire age divided by 62 at 6,000 and 9,000 episodes. Pair seeds 17, 29 and 43. Preserve the original training prefix and continue at epsilon 0.03. The additional 1,000 cases per family per seed start at training replicate 200000 plus 1000 times the seed index. Keep initialization, pace inputs, reward, optimizer and replay settings matched.

Use validation replicates 90000 through 90127 in each family. Compare each candidate to the binned 6,000-episode control. Recommend a candidate only if its mean predictable-wear time improves, its mean safety-car gain against fixed stays within one second of the control or improves, and its equal-weight mean improves. Rank eligible variants by equal-weight mean. Report all results, including seed variation. No test selection or replacement of frozen policies.

For a controlled Q probe force a medium first stint through lap 50. At each lap measure stay minus the highest legal pit Q, scaled back to seconds, before forcing the car to continue. These are network estimates on common states, including states outside the normal policy trajectory.
