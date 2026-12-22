# Follow-up evaluation protocol

Defined before evaluating the new test races. The question arose after seeing the original results.

- Use age observations for all four learners. Compare zero Q, zero Q with model shaping, the existing model-initialized shaped Q and a Double DQN. Include frozen initialization, fixed and rolling age controls. Rolling pace gets extra information and is contextual only.
- Match 6,000 episodes per seed (17, 29, 43), scenarios and exploration schedule. Use the final checkpoint for all primary comparisons. No selection on this cohort.
- The network receives the same age bins and public features as the table. Use the cold table reward plus positive scaling (divide by 30). Uniform replay, masked Double DQN, two 64-unit ReLU layers, Adam 0.001, 128 samples every 16 steps after 2,048 steps, target copy every 250 updates.
- Evaluate 128 scenarios per family from test replicates 10000 through 10127, separate from the original 0 through 127. Average seeds within each case. Primary comparison is trained model Q versus its frozen initialization on safety-car races. Also report equal-family savings versus fixed, individual families, seed spread and pit behavior.
- Use 10,000 paired scenario bootstrap draws within family, conditional on trained seeds. Treat secondary comparisons as exploratory. No claim of real-world performance.
