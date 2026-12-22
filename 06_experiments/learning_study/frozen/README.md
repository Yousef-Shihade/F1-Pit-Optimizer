# Frozen follow-up policies

The original nine NumPy files contain final policies for seeds 17, 29 and 43 after 6,000 training races. The cold and shaped tables use zero as the fallback for unseen observations. Double DQN stores the three linear layers as alternating weight and bias arrays. The original model-based policies remain in stage 5.

The [replay instructions](../README.md#reproduce) verify each file against [SHA-256 checksums](sha256.json) and compare the resulting decisions' stop counts, first pit laps and elapsed times against the saved records. Retraining uses a separate output directory. The files support inference only.

## Matched neural policies

Six additional files prefixed with `phase_` store the 16-input age and pace networks. [Checksums](phase_sha256.json) protect the saved arrays. See the [pace study](../README.md#pace-aware-double-dqn) for replay and retraining.
