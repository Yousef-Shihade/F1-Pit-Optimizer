# Frozen follow-up policies

The original nine NumPy files contain final policies for seeds 17, 29 and 43 after 6,000 training races. The cold and shaped tables use zero as the fallback for unseen observations. Double DQN stores the three linear layers as alternating weight and bias arrays. The original model-based policies remain in stage 5.

The [replay instructions](../README.md#reproduce) verify each file against [SHA-256 checksums](sha256.json) and compare the resulting decisions' stop counts, first pit laps and elapsed times against the saved records. Retraining uses a separate output directory. The files support inference only.

## Matched neural policies

Six additional files prefixed with `phase_` store the 16-input age and pace networks. [Checksums](phase_sha256.json) protect the saved arrays. See the [pace study](../README.md#pace-aware-double-dqn) for replay and retraining.

The three timing_exact checkpoints are validation candidates. Load with ExactAge.load from timing.py, which uses continuous age. See [hashes](timing_sha256.json). They have not undergone final independent testing.

## Final evaluation

The 24 final networks use [separate checksums](final_sha256.json). See [replay instructions](../final_reproduction.md) for the paired design and execution. The three validation checkpoints above were excluded from this new cohort.

## Dueling extension

The 12 dueling checkpoints use [separate checksums](dueling_sha256.json). Load with DuelingPolicy to sum the scalar value and action advantages. See [replay instructions](../dueling_reproduction.md).

## Extended training

The 48 budget checkpoints store four inference snapshots for each of six paired seeds and two architectures. See [checksums](budget_sha256.json) and the [reproduction guide](../budget_reproduction.md). Continuation files are local only.

## Longer pace history

The six history networks use 20 inputs. Use HistoryEnv and HistoryPolicy together. See [checksums](history_sha256.json) and [instructions](../README.md#longer-pace-history).
