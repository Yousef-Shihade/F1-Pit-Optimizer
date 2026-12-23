# Reproducing the independent evaluation

Read the [locked design](final_protocol.md) first. Run the commands in this folder using a Python 3.12 environment with the [simulation dependencies](../../03_race_simulator/requirements.txt). The saved tables and frozen network replay require no PyTorch or historical downloads. Scripts regenerate outputs in place. Use a separate working copy for a new run.

## Rebuild the tables and plots

```powershell
$python = "../.venv/Scripts/python.exe"
& $python -B final_analysis.py
& $python -B final_plots.py
& $python -B -m unittest test_final
```

Each [row](final_races.csv.gz) gives the scenario family and seed, policy and training seed, elapsed seconds and a 62-character action string. Read actions as strings to retain leading zeros. Zero means stay out. Codes 1, 2 and 3 install soft, medium and hard tires at lap end. A zero training seed denotes a deterministic reference. The independently reconstructed times use each stint's starting lap, compound and age with the simulator's additive cost arrays.

[Effects](final_effects.csv) are reference time minus agent time. Intervals are the 2.5th and 97.5th percentiles of 10,000 crossed draws. Within each family, each draw samples 1,024 case indices with replacement. Each draw also samples 12 paired training runs with replacement, shared across families. We apply the same case and run weights across contrasts. The equal mix averages the three family means within each draw. Earlier RL baselines average their three fixed policies per case. For these baselines the interval covers scenario variability only. The [seed table](final_seeds.csv) reports average savings, stop count, first stop lap, fraction faster than fixed, fraction pitting on consecutive laps, and fifth percentile of savings within each family.

## Replay the checkpoints

Group zero evaluates fixed, rolling planners, selected tabular policies and plain Double DQN. Groups one through four load the 24 new networks from the [checksum manifest](frozen/final_sha256.json). The three-lap model uses PacePolicy and the continuous model uses ExactAge. The original trained weights are never updated during evaluation. Each group writes its own intermediate file under the ignored output directory.

```powershell
foreach ($part in 0,1,2,3,4,"collect") {
    & $python -B final_eval.py $part
    if ($LASTEXITCODE) { throw "Evaluation failed" }
}
```

Repeat the table and plot commands after collection.

## Retrain in a separate working copy

This replaces the checkpoint files in that copy. To retain the published controls, keep the original workspace untouched. The following loop runs sequentially. Independent seeds can run concurrently. Results may differ across floating-point implementations.

```powershell
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
foreach ($seed in 1101..1112) {
    & $python -B final_train.py $seed
    if ($LASTEXITCODE) { throw "Training failed" }
}
& $python -B final_eval.py seal
```

Only seal after all runs finish. Then replay the new checkpoints and rebuild the tables and plots. No evaluation results enter training.
