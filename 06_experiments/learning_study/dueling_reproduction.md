# Reproduce the dueling extension

Run these commands in the learning study folder. Use a separate working copy when retraining or regenerating reference files. Offline replay and analysis need only the simulator dependencies and Python 3.12.

## Rebuild the analysis from race records

```powershell
$python = "../.venv/Scripts/python.exe"
& $python -B dueling_eval.py analyze
& $python -B dueling_plots.py
```

The [records](dueling_races.csv.gz) contain a 62-character action string per race. Read it as text to preserve leading zeros. Action zero means stay out. Actions one through three fit soft, medium and hard tires respectively at lap end. [Effects](dueling_effects.csv) use reference time minus agent time. The [seed breakdown](dueling_seeds.csv) reports performance against fixed. The [paired bootstrap](final_analysis.py) resamples both training pairs and scenarios as in the [previous evaluation](final_reproduction.md). The planner and fixed schedule are deterministic references.

## Replay all frozen policies

Group zero scores the two planners. Groups 1 to 3 score the standard networks and 4 to 6 score the dueling networks. Each group writes a separate intermediate table. Collection validates the complete pairing and replaces the extension's compressed results. The earlier final experiment is separate.

```powershell
foreach ($part in 0,1,2,3,4,5,6,"collect") {
    & $python -B dueling_eval.py $part
    if ($LASTEXITCODE) { throw "Dueling evaluation failed" }
}
& $python -B dueling_plots.py
```

## Retrain the extension

The existing standard controls are the binned policies from [final training](final_train.py). The commands below replace the dueling checkpoints only. Use the same CPU environment for both architectures. Different libraries and CPUs can produce different optimization trajectories.

```powershell
& $python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
foreach ($seed in 1101..1112) {
    & $python -B dueling.py $seed
    if ($LASTEXITCODE) { throw "Dueling training failed" }
}
& $python -B dueling_eval.py seal
```

Repeat the frozen replay and run `& $python -B -m unittest test_dueling` to check the heads, inference and reconstructed race costs.
