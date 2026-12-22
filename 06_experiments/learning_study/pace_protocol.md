# Double DQN pace comparison

Defined before evaluation. Train two networks for each of seeds 17, 29 and 43 with identical initial weights, replay settings and training scenarios. Use the 6,000-episode final checkpoints with Adam 0.0003 and target copies every 250 updates. Both use a fresh-medium, phase-specific reward reference. Only the pace arm receives the two extra signals. Zero both channels in the age control.

Primary contrast is seconds saved by pace versus matched age on safety-car races. Evaluate 256 test cases per family starting at replicate 80000. Secondary comparisons include equal-family means, fixed, original Double DQN and rolling pace, pit frequency and consecutive stops. Use paired scenario bootstrap conditional on the three training runs and show run variation. Original DQN differs in several settings, so comparisons to it cannot identify a single cause. No checkpoint selection or extra penalty for pitting.
