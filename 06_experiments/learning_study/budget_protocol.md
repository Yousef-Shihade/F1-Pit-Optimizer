# Extended training protocol

Set before runs. Six fresh paired seeds 2101-2106. Use the previous binned pace Double DQN and lecture 10 dueling implementation. Adam 0.0003, original exploration schedule with floor 0.03 after 4800 episodes. For seed index j, use training replicates starting at 500000 + 16000j, cycling families. Evaluate the same trajectory at 6000, 12000 and 24000 episodes. No restart between checkpoints.

Use 128 fresh validation cases per family starting at 810000. Extend BOTH architectures to 48000 if either improves its equal-family validation mean by at least 0.25 seconds from 12k to 24k and improves in at least four of six runs. This screening threshold avoids doubling compute for a small or isolated change. Select one budget per architecture by maximum equal-family validation gain, including 6k and breaking ties toward shorter training.

Only after selection, score the two selected budgets and their matched 6k controls, fixed and rolling pace on 1024 new test cases per family starting at 820000. Primary contrast is selected dueling versus 6k dueling. If 6k wins validation there is no new dueling policy to compare. Preserve all runs. Other comparisons descriptive. Use paired crossed bootstrap with 10000 draws. Results conditional on the simulator, selected budgets and six training pairs. A finite learning curve does not prove convergence.
